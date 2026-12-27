"""Independently enforce each registered split publication format."""
import pytest

from intentbench.workloads.submitted import build, grouped_pair


def test_splitk_uses_each_writers_declared_storage():
    torch = pytest.importorskip("torch")
    workload = build("triton/splitk_paged_attention")
    case = workload.cases[0]
    query = torch.randn(1, 4, 8, dtype=torch.float16)
    k, v = (torch.randn(2, 3, 2, 8, dtype=torch.float16) for _ in range(2))
    data = (query, k, v, torch.tensor([0, 2]), torch.tensor([1, 0]),
            torch.tensor([5]), torch.tensor([0, 1, 2]), 8 ** -.5)
    primary = workload.oracle(case, data)
    precise = workload.fp64_oracle(case, data)
    assert primary.dtype == torch.float16 and precise.dtype == torch.float64
    assert set(workload.implementations) == {"intent:triton", "intent:cutile", "triton"}
    for name in workload.implementations:
        assert torch.equal(workload.expected_for(name, primary, precise), precise.bfloat16())
        assert workload.expected_for(name, primary, precise).dtype == torch.bfloat16
        with pytest.raises(ValueError, match="independent FP64"):
            workload.expected_for(name, primary, primary)
    group = grouped_pair("triton/splitk_paged_attention")
    for target in ("triton", "cutile"):
        for author in ("paged_decode", "paged_online_decode"):
            label = f"intent:{target}@{author}"
            assert label in group.implementations
            assert group.expected_for(label, primary, precise) is primary
        for author in ("splitk_paged_gqa_decode", "splitk_paged_online_decode"):
            label = f"intent:{target}@{author}"
            assert label in group.implementations
            assert group.expected_for(label, primary, precise).dtype == torch.bfloat16
            with pytest.raises(ValueError, match="independent FP64"):
                group.expected_for(label, primary, None)
    # A half-precision intermediate would double round this oracle value.
    exact = torch.tensor([1. + 1. / 256 + 1. / 8192], dtype=torch.float64)
    assert not torch.equal(exact.bfloat16(), exact.half().bfloat16())
    for name in group.output_dtypes:
        assert torch.equal(group.expected_for(name, exact.half(), exact), exact.bfloat16())
    ordinary = build("triton/paged_gqa_decode")
    for label in ordinary.implementations:
        assert ordinary.expected_for(label, primary, precise) is primary


def test_xformers_workspace_preserves_the_submitted_storage(monkeypatch):
    """Inspect actual adapter allocations on CPU without loading CUDA kernels."""
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from intentbench.references.xformers.attention.splitk import splitk_kernels_runtime as runtime

    monkeypatch.setattr(runtime, "load_splitk_source",
                        lambda: SimpleNamespace(_get_splitk_kernel=lambda n: None, _splitK_reduce=None))
    q = torch.zeros(2, 4, 32, dtype=torch.float16)
    k, v = (torch.zeros(32, 16, 2, 32, dtype=q.dtype) for _ in range(2))
    args = (torch.tensor([0, 16, 32]), torch.arange(32), torch.tensor([256, 247]), .125)
    state = runtime._prepare((q, k, v, *args))
    assert state["splits"] == 8
    for key in ("q", "key_source", "value_source"):
        assert state[key].dtype == torch.float16
    for key in ("partial_output", "output"):
        assert state[key].dtype == torch.bfloat16
    for key in ("partial_lse", "output_lse"):
        assert state[key].dtype == torch.float64
    with pytest.raises(RuntimeError, match="incompatible GQA ABI"):
        runtime._prepare((q[:, :3], k, v, *args))

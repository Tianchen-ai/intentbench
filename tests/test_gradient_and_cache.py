import pytest

from intentbench.studies.historical import trials
from intentbench.workloads import convolution_update as conv, normalization_backward as norm


def test_coordinate_sets_retain_original_call_boundaries():
    groups = [(conv.STUDIES, "cuda_event"), (norm.STUDIES, "cuda_graph")]
    rows = tuple(trials())
    for studies, cuda_method in groups:
        for source, name in studies:
            matches = [t for t in rows if t.name == name and t.tier == source]
            if source == "mojo":
                assert len(matches) == 1
                assert matches[0].measurement["scope"] == "host_call"
                assert matches[0].baseline == "torch"
            else:
                assert len(matches) == 4
                assert {t.target for t in matches} == {"triton", "cutile"}
                assert all(t.measurement["method"] == cuda_method and t.baseline == source for t in matches)


@pytest.mark.parametrize("shape", [(11, 17), (3, 15, 19)])
def test_normalization_adjoint_with_saved_moments(shape):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(9)
    x = torch.randn(shape, generator=rng, dtype=torch.float64, requires_grad=True)
    dy = torch.randn(shape, generator=rng, dtype=x.dtype)
    w = torch.randn(shape[1], generator=rng, dtype=x.dtype, requires_grad=True)
    b = torch.zeros_like(w, requires_grad=True)
    if x.ndim == 2:
        y = torch.nn.functional.layer_norm(x, (shape[1],), w, b)
        rows = x
    else:
        y = torch.nn.functional.group_norm(x, 5, w, b)
        rows = x.reshape(shape[0] * 5, -1)
    mean, inv = rows.mean(1), torch.rsqrt(rows.var(1, correction=0) + 1.e-5)
    expected = torch.autograd.grad(y, (x, w, b), dy)
    result = norm.reference(None, (x, dy, w, mean, inv), ideal=True)
    torch.testing.assert_close(result, expected)


def test_cache_is_a_result_and_is_restored_before_each_call():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float16)
    initial = torch.arange(12, dtype=x.dtype).reshape(2, 2, 3)
    data = (x, initial.clone(), torch.ones((2, 3), dtype=x.dtype), torch.zeros(2, dtype=x.dtype))
    call = conv.prepare("mojo", "causal_conv_update", None, "torch", None, data, None)
    expected = conv.reference(None, data)
    for _ in range(2):
        call.reset()
        call.launch()
        torch.testing.assert_close(call.result(), expected)
    torch.testing.assert_close(data[1], initial)
    assert not call.replayable


def test_projected_controls_match_their_historical_operator_and_timer():
    from intentbench.loading import load_workload

    projected = [t for t in trials() if t.workload.startswith("segment-folds/")]
    assert len(projected) == 6
    for t in projected:
        assert len(t.records) == 2
        assert t.case in {c.name for c in load_workload(t.workload).cases}
        assert t.measurement["scope"] == ("host_call" if t.target == "mojo" else "operator")
        a, b = t.configurations.values()
        assert a["exits"] == b["exits"]
        off, on = (next(iter(cfg["nodes"].values())) for cfg in (a, b))
        assert off["decisions"] == on["decisions"]
        changed = [key.split("::")[1] for key in off["optimizations"]
                   if off["optimizations"][key] != on["optimizations"][key]]
        assert changed == ["bound-projected-segments" if t.name == "prune" else "join-projected-moments"]


def test_nonfinite_members_affect_only_their_visible_prefixes():
    import numpy as np
    from intentbench.studies.revision import correctness
    from intentbench.workloads.segment_folds import build, oracle, sample

    group = [t for t in correctness() if t.name == "visible_prefix"]
    assert len(group) == 15
    for t in group:
        assert len(t.configurations) == 4 and t.check_only and not t.witness
        case = next(c for c in build(t.target).cases if c.name == t.case)
        expected = oracle(case, sample(t.target, case, t.seed))
        assert np.all(expected[:, :, :64] == 1)
        assert np.isnan(expected[:, :, 64:, 0]).all()
        assert np.isposinf(expected[:, :, 64:, 1]).all()
        assert np.isneginf(expected[:, :, 64:, 2]).all()
        assert np.all(expected[:, :, 64:, 3:] == 1)

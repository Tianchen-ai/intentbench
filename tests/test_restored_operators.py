"""Exercise the original host references without invoking a performance timer."""

from dataclasses import replace

import pytest

from intentbench.model import Environment
from intentbench.studies.historical import trials
from intentbench.workloads import submitted, updates
from intentbench.fixtures.attention_context import SHAPES


def test_split_merge_keeps_the_submitted_partial_format_and_permissions():
    spec = submitted.GPU_EXTRA["cutile"]["splitk_attention_reduce"]
    assert spec.symbol == "merge_context" and spec.author == "merge_context_exp2"
    assert (spec.dtype, spec.shape) == ("bfloat16", (8, 32, 16, 128))
    assert {t.target for t in trials() if t.name == "splitk_attention_reduce"} == {"triton", "cutile"}


@pytest.mark.parametrize("name", ["geglu_tanh", "grouped_gemm_backward", "barrier_option_paths"])
def test_permissions_use_executed_output_view(name, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    intentdsl = pytest.importorskip("intentdsl")
    spec = (submitted.Operator(name, "float32", (), 0.) if name == "barrier_option_paths"
            else submitted.OPERATORS["mojo"][name])
    args = {
        "geglu_tanh": (torch.empty(4, 12, dtype=torch.float16),),
        "grouped_gemm_backward": (torch.empty(4, 3), torch.empty(4, 5), torch.tensor([0, 1, 4])),
        "barrier_option_paths": (17, 1., 1., 1., 0., 0.),
    }[name]
    bound = []

    class Kernel:
        root = b""

        def __call__(self, *values, outputs=None):
            return outputs if outputs is not None else values[-1]

        def compilation_target(self, *inputs, outputs=None):
            bound.append((inputs, outputs))
            return nullcontext(SimpleNamespace(describe=lambda: {}))

    kernel = Kernel()
    kernel.args = args
    monkeypatch.setattr(intentdsl, "jit", lambda *a, **kw: kernel)
    monkeypatch.setattr(submitted, "load_intent_examples", lambda env: SimpleNamespace(**{spec.symbol: object()}))
    call = submitted.generated(spec, "mojo", None, args, Environment(threads=8))
    call.launch()
    assert call.permissions()["backend"] == "mojo"
    assert len(bound) == 1 and bound[0][0] == args and bound[0][1] is call.result()


def test_gpu_split_reduction_retains_the_original_comparator_and_output():
    gpu = updates.STUDIES["triton", "scaled_fp8_splitk_gemm"]
    cpu = updates.STUDIES["mojo", "scaled_fp8_splitk_gemm"]
    assert gpu == replace(cpu, author="scaled_fp8_splitk_atomic")
    assert cpu.author == "scaled_fp8_splitk_matmul"
    assert gpu.state == (2,)
    assert updates.build("triton/scaled_fp8_splitk_gemm").default_baseline == "triton"


def test_source_coverage():
    scheduled = {(t.tier, t.name, t.target): t for t in trials()}
    for key in updates.STUDIES:
        source, name = key
        _, targets = submitted.coordinates(source, name)
        for target in targets:
            assert scheduled[source, name, target].baseline == ("torch" if source == "mojo" else source)
    for name in (
        "gemma_decode",
        "attention_sink_decode",
        "attention_sink_prefill",
        "mla_prefill",
        "splitk_mla_decode",
        "absorbed_mla_decode",
        "splitk_attention_reduce",
    ):
        for target in ("triton", "cutile"):
            row = scheduled["cutile", name, target]
            assert row.baseline == "cutile"
            direct = name in {
                "gemma_decode",
                "attention_sink_decode",
                "attention_sink_prefill",
                "splitk_mla_decode",
            }
            assert row.measurement["method"] == ("cuda_event" if direct else "cuda_graph")


@pytest.mark.parametrize("op", sorted((set(SHAPES) - {"merge_context"}) | {"splitk_paged_gqa_decode"}))
def test_context_sources(op):
    torch = pytest.importorskip("torch")
    shapes = {
        "mla_prefill": (2, 4, 1, 7, 8, 4),
        "paged_mla_decode": (2, 4, 12, 8, 4, 3),
        "block_causal_attention": (1, 256, 2, 8),
        "varlen_block_causal_attention": ((256, 128), 2, 8),
        "varlen_gqa_decode_with_sink_logits": ((72, 15), 4, 2, 8),
        "native_sparse_attention": (1, 128, 4, 2, 8),
        "block_sparse_gqa_decode": (2, 4, 2, 160, 8, 4, 2),
        "splitk_paged_gqa_decode": (2, 4, 2, 8, 128, 16, 4),
        "paged_mla_decode_partials": (2, 4, 12, 8, 4, 3),
        "paged_gqa_decode_attention": (4, 2, 8, 3, (7, 5)),
        "flash_varlen_gqa_prefill": (4, 2, 8, (7, 5)),
        "absorbed_mla_prefill": (2, 4, 7, 8, 4),
        "absorbed_mla_decode": (2, 4, 7, 8, 4),
        "splitk_mla_decode": (2, 4, 7, 8, 4),
    }
    spec = replace(submitted.OPERATORS["mojo"][op], shape=shapes.get(op, (2, 4, 2, 7, 8)))
    data = submitted.inputs("mojo", spec, None, 0)
    expected = submitted.oracle(spec, None, data)
    call = submitted.reference("mojo", op, spec, None, data, Environment(threads=8))
    call.launch()
    torch.testing.assert_close(call.result(), expected, atol=spec.atol, rtol=spec.rtol)


@pytest.mark.parametrize("name", sorted(name for source, name in updates.STUDIES if source == "mojo"))
def test_fixed_reference_and_reset(name):
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    ids = torch.tensor([3, 1, 3, 1], dtype=torch.int32)
    matrix = torch.randn(3, 4, 4)
    spd = matrix @ matrix.mT + torch.eye(4)
    vector = torch.randn(11)
    half = torch.bfloat16 if name == "rope_qk_bf16_inplace" else torch.float16

    def view(*shape):
        return torch.randn(shape, dtype=half)

    samples = {
        "unique_consecutive": (
            torch.tensor([[1, 1, 0, 2, 2]], dtype=torch.int32),
            torch.zeros(1, 5, dtype=torch.int32),
        ),
        "adamw_split": (
            vector,
            vector.clone(),
            torch.randn(11),
            torch.rand(11) + 0.5,
            0.001,
            0.9,
            0.999,
            10.0,
            1000.0,
            1.0e-8,
            0.01,
        ),
        "fp8_groupwise_quantize": (torch.randn(3, 256).bfloat16(), torch.zeros(3, 2), 1.0e-12),
        "per_token_fp8": (torch.randn(3, 256), torch.zeros(3, 2), 1.0e-4),
        "scaled_fp8_splitk_gemm": (
            view(3, 2, 4, 16).to(torch.float8_e4m3fn),
            view(2, 4, 16, 5).to(torch.float8_e4m3fn),
            view(3, 5),
            0.5,
            0.75,
        ),
        "partitioned_two_pass_max": (-torch.rand(4, 11),),
        "padded_rope_cache_update": (view(1, 48, 8), torch.tensor([8193], dtype=torch.int32), 10000.0, 1.0),
        "reshape_and_cache": (
            view(2, 3, 4),
            view(2, 3, 4),
            torch.tensor([2, 1], dtype=torch.int32),
            view(3, 2, 3, 4),
            view(3, 2, 3, 4),
        ),
        "flaggems_fp8_mqa_logits": (
            view(3, 4, 16).to(torch.float8_e4m3fn),
            view(7, 16).to(torch.float8_e4m3fn),
            torch.rand(7),
            torch.rand(3, 4),
            torch.tensor([0, 1, 4], dtype=torch.int32),
            torch.tensor([6, 7, 4], dtype=torch.int32),
        ),
        "token_sparse_mla_prefill": (
            view(3, 2, 5).bfloat16(),
            view(3, 2, 3).bfloat16(),
            view(7, 5).bfloat16(),
            view(7, 3).bfloat16(),
            torch.tensor([[1, 1], [-1, 4], [-1, 7]], dtype=torch.int32),
            0.5,
        ),
        "token_sparse_mla_value_prefill": (
            view(3, 2, 5).bfloat16(),
            view(3, 2, 3).bfloat16(),
            view(7, 5).bfloat16(),
            view(7, 4).bfloat16(),
            view(7, 3).bfloat16(),
            torch.tensor([[1, 1], [-1, 4], [-1, 7]], dtype=torch.int32),
            0.5,
        ),
        "attention_backward": (
            view(2, 4, 7, 8),
            view(2, 2, 7, 8),
            view(2, 2, 7, 8),
            view(2, 4, 7, 8),
            view(2, 4, 7, 8),
            torch.randn(2, 4, 7),
            0.25,
        ),
        "mhc_post": (
            torch.randn(7, 4, 11).bfloat16(),
            torch.randn(7, 11).bfloat16(),
            torch.randn(7, 4),
            torch.randn(7, 4, 4),
        ),
        "mhc_sinkhorn": (torch.randn(7, 4, 4),),
        "mhc_gemm_rms_scale": (
            torch.randn(7, 64).bfloat16(),
            torch.randn(64, 24).bfloat16(),
            torch.randn(24).bfloat16(),
        ),
        "varlen_causal_conv1d": (
            torch.randn(7, 3).bfloat16(),
            torch.tensor([0, 5, 7]),
            torch.tensor([[0, 0], [1, 0]], dtype=torch.int32),
            torch.randn(3, 4),
            torch.randn(3),
        ),
        "flaggems_fused_adamw": (
            vector,
            vector.clone(),
            torch.randn(11),
            torch.rand(11) + 0.5,
            0.001,
            0.9,
            0.999,
            1 - 0.9**10,
            1 - 0.999**10,
            1e-8,
            0.01,
        ),
        "scaled_index_add": (view(5, 1, 8), torch.tensor([2, 0]), view(2, 1, 8), view(8), 0.5),
        "atomic_compare_exchange": (torch.tensor([0, 1, -1, 0], dtype=torch.int32),),
        "embedding_backward_atomic": (ids, torch.randn(4, 9), torch.randn(6, 9)),
        "moe_count_routes_product_domain": (ids.view(2, 2), torch.arange(5, dtype=torch.int32)),
        "flaggems_triangular_solve": (spd.tril(), torch.randn(3, 4)),
        "cholesky": (spd,),
        "batched_cholesky_right_looking": (spd,),
        "householder_qr": (torch.randn(2, 6, 3),),
    }
    samples["reshape_and_cache_split"] = samples["reshape_and_cache"]
    if name == "sparse_mla_backward":
        from intentbench.references.pytorch_cpu import prepare_sparse_mla_backward

        q, kv, dy = (torch.randn(s).bfloat16() for s in ((1, 4, 4, 8), (1, 5, 2, 8), (1, 4, 4, 6)))
        rows = torch.tensor([[0, 5, 5], [1, 0, 1], [0, 2, -1], [1, 2, 3]]).int()
        indices = rows.view(1, 4, 1, 3).expand(1, 4, 2, 3).contiguous()
        out, logs, _ = prepare_sparse_mla_backward(q, kv, dy, indices, 0.5)
        samples[name] = (q, kv, dy, indices, out, logs, 0.5)
    samples["nvfp4_quantize"] = (
        torch.randn(128, 128).bfloat16(),
        torch.ones(1),
        torch.zeros(128, 64, dtype=torch.uint8),
        torch.zeros(1, 2, 32, 4, 4, dtype=torch.uint8),
    )
    samples["adafactor"] = (
        torch.randn(4, 7) * 0.01,
        torch.randn(4, 7),
        torch.rand(4) * 0.01,
        torch.rand(7) * 0.01,
        torch.zeros(1),
        0.8,
        0.01,
        1.0e-8,
    )
    samples["adafactor_scalar_product"] = samples["adafactor"]
    samples["moe_expert_ffn"] = (
        view(4, 6) * 0.1,
        torch.tensor([0, 2, 6]),
        torch.tensor([0, 2, 4, 5, 3, 1]),
        torch.tensor([1, 2, 3, 0, 1, 2]),
        torch.rand(6),
        view(2, 6, 7) * 0.25,
        view(2, 7, 6) * 0.25,
        torch.zeros(4, 6),
    )
    if name == "group_norm_silu_backward":
        # The original ATen call fixes N,C,S,G at the published shape.
        samples[name] = updates.inputs(name, "cpu", None, 0)
    if name.startswith("rope_qk"):
        n = 64 if name == "rope_qk_partial" else 128
        data = (view(2, 4, 3, 128), view(2, 2, 3, 128), view(1, 3, n), view(1, 3, n))
    else:
        data = samples[name]
    workload = updates.build("mojo/" + name)
    (case,) = workload.cases
    saved = tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in data)
    expected = workload.oracle(case, data)
    call = workload.implementations["torch"].prepare(case, data, Environment(threads=8))

    def compare(x, y, tol):
        if isinstance(tol, tuple):
            for a, b, t in zip(x, y, tol, strict=True):
                compare(a, b, t)
        elif x.dtype == torch.float8_e4m3fn:
            assert x.dtype == y.dtype
            torch.testing.assert_close(x.float(), y.float(), atol=tol.atol, rtol=tol.rtol)
        else:
            torch.testing.assert_close(x, y, atol=tol.atol, rtol=tol.rtol)

    for _ in range(2):
        if call.reset:
            call.reset()
        call.launch()
        compare(call.result(), expected, workload.tolerance)
        torch.testing.assert_close(saved, data, atol=0, rtol=0)


def test_empty_sparse_row_preserves_forward_nonfinites():
    torch = pytest.importorskip("torch")
    from intentbench.references.pytorch_cpu import prepare_sparse_mla_backward
    from intentbench.references.latent import gradient

    q, kv, dy = (torch.ones(s, dtype=torch.bfloat16) for s in ((1, 2, 2, 4), (1, 3, 1, 4), (1, 2, 2, 3)))
    ids = torch.tensor([[[[3, 3]], [[0, 3]]]], dtype=torch.int32)
    out, logs, backward = prepare_sparse_mla_backward(q, kv, dy, ids, 0.5)
    expected = gradient(q, kv, dy, ids, out, logs, 0.5)
    actual = backward()
    assert actual[0][:, 0].isnan().all() and actual[0][:, 1].isfinite().all()
    assert actual[1].isfinite().all()
    torch.testing.assert_close(actual, expected, equal_nan=True)


def test_alignment_with_padding_and_out_of_order_tickets():
    torch = pytest.importorskip("torch")
    from intentbench.workloads import routes

    inputs = (torch.tensor([[3, 1], [3, 3], [1, 2]], dtype=torch.int32),)
    expected = routes.reference(None, inputs)
    call = routes.prepare("torch", None, inputs, Environment(threads=8))
    call.launch()
    ids, labels, total = call.result()
    ids[:2] = ids[:2].flip(0)
    torch.testing.assert_close(routes.canonicalize((ids, labels, total)), expected)
    with pytest.raises(ValueError):
        routes.canonicalize((ids, labels, total + 1))


def test_packed_sign_and_lane_order():
    torch = pytest.importorskip("torch")
    from intentbench.references import algebra, pytorch_cpu

    values = torch.arange(-8, 8, dtype=torch.int8).reshape(1, 16)
    codes = torch.arange(24, dtype=torch.uint8).reshape(3, 8) * 11
    for name, data, baseline in (
        ("w4a8_gemm", (values, codes), pytorch_cpu.w4a8_packed_matmul),
        ("bitnet_int2_decode", (values, codes[:, :4].contiguous()), pytorch_cpu.bitnet_int2_matmul),
        (
            "weight_only_int4",
            (
                values.repeat(2, 4).half(),
                torch.randint(-9999, 9999, (8, 3), dtype=torch.int32),
                torch.ones(1, 3).half(),
            ),
            pytorch_cpu.weight_only_int4_matmul,
        ),
    ):
        torch.testing.assert_close(algebra.evaluate(name, data), baseline(*data), atol=0, rtol=0)

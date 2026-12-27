"""Check the original PyTorch calls against the independent CPU definitions."""

import pytest

from intentbench.fixtures.structured_specs import CASES
from intentbench.harness.numerics import evaluate_outputs


def test_similarity_requires_finite_outputs_and_never_falls_back():
    torch = pytest.importorskip("torch")
    limit = CASES["fp8_e5m2_gemm"][3]

    def check(x, y):
        return evaluate_outputs(torch.tensor([x]), torch.tensor([y]), spec=limit)

    assert check(0.0, 0.0).passed
    assert check(1.0, 1.04).passed
    assert not check(1.0, 1.05).passed
    assert not check(float("inf"), float("inf")).passed


@pytest.mark.parametrize("name", sorted(CASES))
def test_structured_cpu_source(name):
    torch = pytest.importorskip("torch")
    from intentbench.references import pytorch_cpu, structured
    from intentbench.workloads.host import limits

    torch.manual_seed(0)

    def half(*shape):
        return torch.randn(shape, dtype=torch.float16)

    def bf(*shape):
        return torch.randn(shape, dtype=torch.bfloat16)

    def fp8(*shape):
        return torch.randn(shape).to(torch.float8_e4m3fn)

    args = {
        "mhc_pre": (bf(3, 4, 8), torch.randn(24, 32), torch.randn(3), torch.randn(24)),
        "causal_conv1d_backward": (half(3, 8, 9), half(8, 4), half(3, 8, 9)),
        "conv2d_nhwc": (half(2, 5, 6, 3), half(3, 3, 3, 4)),
        "dequant_bf16_fp4": (bf(4, 64), torch.randint(256, (5, 32), dtype=torch.uint8)),
        "deepgemm_fp8_2xacc": (fp8(2, 2, 128), fp8(256, 2, 128), torch.rand(2, 2), torch.rand(2, 2)),
        "block_sparse_gemm": (half(6, 8), half(8, 12), torch.randint(2, (2, 3, 4), dtype=torch.uint8)),
        "sparse_2to4_gemm": (*pytorch_cpu.make_sparse_2to4_inputs(3, 32), half(32, 8)),
        "linear_attention_forward": (half(1, 65, 2, 8), half(1, 65, 2, 8), half(1, 65, 2, 4), 0.25),
        "linear_attention_backward": (*[half(1, 128, 2, 8) for _ in range(4)], 0.25),
        "fp8_e5m2_gemm": tuple(half(8, 16).to(torch.float8_e5m2) for _ in range(2)),
        "dropout_residual_rms_norm": (
            bf(7, 16),
            bf(7, 16),
            bf(16),
            bf(7, 16),
            bf(7, 16),
            17,
            0.9,
            1 / 0.9,
            1 / 16,
            1.0e-6,
            1.0,
        ),
    }
    if name == "barrier_option_paths":
        import numpy as np

        expected = pytorch_cpu.philox_uniform(17, np.arange(103))
        torch.testing.assert_close(structured.uniform(17, 103), expected, atol=0.0, rtol=0.0)
        return
    data = args[name]
    _, fn, _, bounds, extra = CASES[name]
    expected = structured.evaluate(name, data)
    high = structured.evaluate(name, data, ideal=True)
    got = getattr(pytorch_cpu, fn)(*data, **extra)
    result = evaluate_outputs(got, expected, high, spec=limits(bounds))
    assert result.passed, result

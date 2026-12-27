"""Original eager CPU boundaries for multi-output and structured operators."""

from ..harness.numerics import ToleranceOverride

CASES = {
    "fp8_e5m2_gemm": (
        "fp8_e5m2_matmul",
        "fp8_matmul",
        "float8_e5m2",
        ToleranceOverride(
            0.0,
            allow_same_fallback=False,
            similarity_limit=0.001,
            reason="Submitted E5M2 normalized similarity error",
        ),
        {},
    ),
    "causal_conv1d_backward": (
        "causal_conv1d_backward",
        "causal_conv1d_backward",
        "float16",
        ((0.0025, 0.0), (0.25, 0.0), (0.25, 0.0)),
        {},
    ),
    "dropout_residual_rms_norm": (
        "dropout_residual_rms_norm",
        "dropout_residual_rms_norm",
        "bfloat16",
        ((0.065, 0.0),) * 4,
        {},
    ),
    "barrier_option_paths": ("barrier_option_paths", "barrier_option_paths", "float32", (0.0003, 0.0), {}),
    "mhc_pre": ("mhc_pre", "mhc_pre", "bfloat16", ((0.01, 0.001), (0.01, 0.001), (0.05, 0.02)), {}),
    "linear_attention_forward": (
        "linear_attention_forward",
        "linear_attention_forward",
        "float16",
        ((0.1, 0.05),) * 2,
        {},
    ),
    "linear_attention_backward": (
        "linear_attention_backward",
        "linear_attention_backward",
        "float16",
        ((0.1, 0.05),) * 3,
        {},
    ),
    "conv2d_nhwc": ("conv2d_nhwc", "conv2d_nhwc", "float16", (0.02, 0.02), {}),
    "dequant_bf16_fp4": ("dequant_bf16_fp4_matmul", "dequant_bf16_fp4_matmul", "bfloat16", (1.0, 0.02), {}),
    "deepgemm_fp8_2xacc": ("deepgemm_fp8_2xacc", "deepgemm_fp8_2xacc", "float8_e4m3fn", (1.0, 0.02), {}),
    "block_sparse_gemm": ("block_sparse_matmul", "block_sparse_matmul", "float16", (0.05, 0.02), {}),
    "sparse_2to4_gemm": ("sparse_2to4_gemm", "sparse_2to4_gemm", "float16", (0.05, 0.02), {}),
}

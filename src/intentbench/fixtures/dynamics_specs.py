"""State transitions, contractions and spatial windows on the CPU."""

# Author entry, comparison function, input type, (absolute, relative) tolerances, reference parameters.
CASES = {
    "chunk_gated_delta": ("chunk_gated_delta", "chunk_gated_delta_fwd", "bfloat16", [[.1, .05], [.1, .05]], {}),
    "mamba_chunk_state": ("mamba_chunk_state", "mamba_chunk_state_fwd", "float16", [0.1, 0.05], {}),
    "mamba_chunk_state_bf16": ("mamba_chunk_state", "mamba_chunk_state_bf16_fwd", "bfloat16", [0.02, 0.02], {}),
    "mamba_chunk_scan": ("mamba_chunk_scan", "mamba_chunk_scan_fwd", "float16", [0.1, 0.05], {}),
    "mamba_chunk_scan_bf16": ("mamba_chunk_scan", "mamba_chunk_scan_fwd", "bfloat16", [0.1, 0.05], {}),
    "mamba_state_passing": (
        "state_passing",
        "mamba_state_passing_fwd",
        "float32",
        [[1e-05, 1e-05], [1e-05, 1e-05]],
        {},
    ),
    "recurrent_gated_delta_fwd": (
        "gated_delta",
        "recurrent_gated_delta_fwd",
        "bfloat16",
        [[0.1, 0.05], [0.1, 0.05]],
        {},
    ),
    "jagged_mean": ("jagged_mean", "jagged_mean", "float32", [2e-05, 1e-05], {}),
    "selective_state_scan": ("selective_state_scan", "selective_state_scan", "float32", [2e-05, 0.0], {}),
    "csr_spmv": ("csr_spmv", "csr_spmv", "int32", [2e-05, 0.0], {}),
    "ragged_grouped_gemm": ("ragged_gemm", "ragged_grouped_gemm", "float16", [0.05, 0.0], {}),
    "ragged_grouped_gemm_bf16": ("ragged_gemm", "ragged_grouped_gemm", "bfloat16", [0.05, 0.02], {}),
    "causal_conv1d": ("causal_convolution", "causal_conv1d", "float16", [0.003, 0.0], {}),
    "causal_conv1d_bf16": ("causal_convolution", "causal_conv1d", "bfloat16", [0.05, 0.05], {}),
    "flaggems_conv1d": ("conv1d_same", "conv1d_same", "float16", [0.02, 0.01], {}),
    "compact_nonzero": ("nonzero", "compact_nonzero", "float32", [[0.0, 0.0], [0.0, 0.0]], {}),
    "ordered_prefix": ("ordered_product_prefix", "ordered_prefix", "float32", [2e-05, 0.0], {}),
    "ordered_prefix_nested": ("ordered_prefix_nested", "ordered_prefix", "float32", [2e-05, 0.0], {}),
    "flash_attention_f16": ("online_attention", "flash_attention_bf16_fwd", "float16", [0.02, 0.02], {}),
    "flash_gqa_attention_f16": (
        "online_grouped_causal",
        "flash_attention_bf16_fwd",
        "float16",
        [0.05, 0.02],
        {"causal": True},
    ),
    "flash_attention_bf16": (
        "online_grouped_causal", "flash_attention_bf16_fwd", "bfloat16", [0.05, 0.02], {}
    ),
    "conv2d": ("conv2d_same", "conv2d", "float16", [0.003, 0.0], {}),
    "conv2d_reduce_order": ("conv2d_reduce_order", "conv2d", "float16", [0.003, 0.0], {}),
}

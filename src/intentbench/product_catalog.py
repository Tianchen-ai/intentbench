"""Product-facing algorithm-family inventory."""

PRODUCT_FAMILIES = {
    "pointwise_reduction": ("program/relu", "program/softmax", "program/cumsum"),
    "matrix_quantization": ("program/gemm", "program/int8_gemm", "program/q4_projection"),
    "attention_streaming": ("program/attention", "program/causal_linear_attention", "program/paged_decode"),
    "normalization": ("program/layer_norm", "program/batch_norm", "weighted_rms_norm"),
    "multi_step_recurrence": ("program/gated_delta", "program/mamba_chunk_state", "group7/retention_recurrence"),
    "indexing_scatter": ("program/embedding", "program/nonzero", "group7/index_add"),
    "sparse_irregular": ("program/csr_spmv", "program/ragged_gemm", "group7/embedding_bag"),
    "multi_kernel_programs": ("program/moe_alignment", "program/group_norm_backward", "program/histogram"),
}
PRODUCT_WORKLOADS = frozenset(name for values in PRODUCT_FAMILIES.values() for name in values)


def product_catalog(registry):
    missing = sorted(PRODUCT_WORKLOADS - set(registry))
    if missing:
        raise ValueError(f"product catalog references unregistered workloads: {missing}")
    return {family: tuple(values) for family, values in PRODUCT_FAMILIES.items()}

"""Product capabilities. Each entry declares its supported targets and references."""
from .matrix import Trial
from ..product_catalog import PRODUCT_FAMILIES


SIZES = ("small", "medium", "large", "tail")
# Only requested by --check-reference on the unaligned correctness input.
TAIL_REFERENCES = {("int8_gemm", "triton"): "aten:padded_int_mm"}
# Target keys follow the public compiler backend names.
COMPARISONS = {
    "relu": {"triton": "cutile", "bangc": "cnnl"},
    "softmax": {"cutile": "triton", "mojo": "aten:cpu", "bangc": "cnnl"},
    "cumsum": {"triton": "torch", "rvv": "aten:cpu"},
    "gemm": {"triton": "triton", "cutile": "triton", "bangc": "cnnl"},
    "int8_gemm": {"triton": "torch", "mojo": "aten:cpu"},
    "q4_projection": {"mojo": "ggml", "rvv": "ggml"},
    "attention": {"triton": "cutile", "cutile": "cutile"},
    "causal_linear_attention": {"mojo": "aten:cpu", "rvv": "aten:cpu"},
    "paged_decode": {"triton": "triton", "bangc": "torch"},
    "layer_norm": {"triton": "triton", "cutile": "triton"},
    "batch_norm": {"triton": "torch", "mojo": "aten:cpu"},
    "weighted_rms_norm": {"mojo": "ggml", "rvv": "ggml", "bangc": "cnnl"},
    "gated_delta": {"cutile": "cutile", "mojo": "ggml"},
    "mamba_chunk_state": {"triton": "triton", "cutile": "triton"},
    "retention_recurrence": {"triton": "torch", "mojo": "aten:cpu"},
    "embedding": {"triton": "triton", "cutile": "triton"},
    "nonzero": {"cutile": "triton", "mojo": "aten:cpu"},
    "index_add": {"triton": "torch", "bangc": "torch"},
    "csr_spmv": {"mojo": "aten:cpu", "rvv": "aten:cpu"},
    "ragged_gemm": {"triton": "triton", "cutile": "cutile"},
    "embedding_bag": {"triton": "torch", "bangc": "torch"},
    "moe_alignment": {"triton": "cutile", "cutile": "cutile"},
    "group_norm_backward": {"triton": "torch", "mojo": "aten:cpu"},
    "histogram": {"cutile": "cub", "bangc": "aten:source"},
}


def shape(name, tier):
    i = SIZES.index(tier)
    tail = tier == "tail"
    if name in {"relu", "softmax", "cumsum", "layer_norm", "weighted_rms_norm"}:
        r, c = ((64, 256), (512, 4096), (4096, 8192), (17, 4093))[i]
        return {"rows": r, "columns" if name == "weighted_rms_norm" else "cols": c}
    if name in {"gemm", "int8_gemm"}:
        return dict(m=127, n=193, k=257) if tail else dict.fromkeys(("m", "n", "k"), (128, 512, 2048)[i])
    if name == "q4_projection":
        return dict(rows=(512, 2048, 4096, 1027)[i], blocks=(2, 8, 16, 16)[i])
    if name in {"attention", "causal_linear_attention"}:
        return dict(seq=(128, 512, 2048, 257)[i])
    if name == "paged_decode":
        return dict(pages=33, last_page=7) if tail else dict(pages=(16, 128, 512)[i])
    if name == "batch_norm":
        return dict(groups=(4, 16, 32, 3)[i], channels=16, length=(128, 512, 2048, 257)[i])
    if name in {"gated_delta", "retention_recurrence"}:
        return dict(seq=(128, 512, 2048, 129)[i])
    if name == "mamba_chunk_state":
        return dict(chunks=(2, 8, 32, 7)[i])
    if name in {"embedding", "nonzero", "index_add"}:
        axis = {"embedding": "tokens", "nonzero": "rows", "index_add": "updates"}[name]
        p = {axis: (128, 4096, 16384, 257)[i]}
        if name == "nonzero" and tail:
            p["empty_rows"] = True
        return p
    if name == "csr_spmv":
        return dict(rows=(512, 8192, 32768, 4093)[i], irregular=tail)
    if name == "ragged_gemm":
        extent = (128, 256, 1024, 256)[i]
        return dict(n=extent, k=extent, empty_segment=tail)
    if name in {"embedding_bag", "moe_alignment"}:
        return {"bags" if name == "embedding_bag" else "tokens":
                (128, 1024, 4096, 257 if name == "embedding_bag" else 4095)[i]}
    if name == "group_norm_backward":
        return dict(length=(64, 256, 1024, 257)[i])
    if name == "histogram":
        return dict(samples=(16384, 262144, 8388608, 8193)[i])
    raise KeyError(name)


def trials():
    from ..loading import load_workload
    for family, workloads in PRODUCT_FAMILIES.items():
        for workload in workloads:
            name = workload.rsplit("/", 1)[-1]
            spec = load_workload(workload)
            for target, baseline in COMPARISONS[name].items():
                for tier in SIZES:
                    reference = TAIL_REFERENCES.get((name, target), baseline) if tier == "tail" else baseline
                    # The cuTile grouped GEMM interface consumes a Python list
                    # of device views. Time both complete launches on the stream.
                    clock = {"method": "cuda_event"} if name == "ragged_gemm" and target == "cutile" else {}
                    # Keep the quotient program as an independent author control.
                    programs = (f"intent:{target}@row-scale",) if name == "softmax" else ()
                    yield Trial(family, name, workload, spec.cases[0].name, target, tier,
                                parameters=shape(name, tier), baseline=reference,
                                implementations=programs,
                                check_only=tier == "tail", measurement=clock)

"""Reproduce a source measurement with the registered comparator and launch boundary."""
from collections import Counter
from .archive import catalog
from .matrix import Trial
from ..workloads.submitted import OPERATORS, task_name, comparator
from ..workloads.vector_rows import ROWS
from ..workloads import classification, convolution_update, host, native_cpu, normalization_backward
from ..workloads import updates


# Source adapters that reset state between invocations, use a dynamic
# workspace or otherwise measure a direct stream launch.
DIRECT_LAUNCH = {
    ("triton", "scaled_fp8_splitk_gemm"),
    ("triton", "padded_rope_cache_update"),
    ("cutile", "sparse_mla_prefill"),
    ("triton", "varlen_causal_conv1d"),
    ("cutile", "mhc_gemm_rms_scale"),
    ("cutile", "mhc_sinkhorn"),
    ("cutile", "moe_alignment"),
    ("cutile", "attention_sink_prefill"),
    ("cutile", "attention_sink_decode"),
    ("cutile", "gemma_decode"),
    ("cutile", "splitk_mla_decode"),
    ("triton", "flaggems_fused_adamw"),
    ("triton", "scaled_index_add"),
    ("triton", "qkv_projection_pipeline"),
    ("triton", "grouped_gemm"),
    ("cutile", "grouped_gemm"),
    ("triton", "causal_conv1d_update"),
    ("triton", "cross_entropy"),
    ("triton", "flash_cross_entropy"),
    ("triton", "moe_expert_projection"),
    ("triton", "moe_splitk_expert_projection"),
    ("cutile", "moe_expert_projection"),
    ("cutile", "grouped_flash_decode"),
    ("cutile", "sliding_window_attention"),
    ("triton", "flaggems_triangular_solve"),
    ("triton", "paged_gqa_decode"),
    ("triton", "splitk_paged_attention"),
    ("cutile", "recurrent_gated_delta"),
    ("cutile", "chunk_gated_delta"),
    ("triton", "flaggems_histogram"),
    ("triton", "flaggems_batch_norm_training"),
    ("triton", "rope_qk"),
    ("cutile", "rope_qk"),
}


def operator(record, path, baseline):
    if record.source == "gpu":
        graph = (record.corpus, record.kernel) not in DIRECT_LAUNCH
        settings = dict(protocol="cuda_external", method="cuda_graph" if graph else "cuda_event", cache="flush",
                        samples=200, warmup=25, paired_rounds=2)
    elif record.source == "cpu" and record.scope == "host_call":
        settings = dict(protocol="host_eager", method="host", cache="warm",
                        samples=7, warmup_ms=25., paired_rounds=2)
    elif record.source == "mlu":
        settings = dict(method="native", cache="warm", samples=10, warmup=0,
                        paired_rounds=1 if baseline else 0)
    else:
        raise ValueError(f"missing timer for {record.key}")
    return Trial(record.source, record.kernel, path, record.case, record.target, record.corpus,
                 baseline=baseline, seed=0, device_model=record.device,
                 measurement=dict(settings, scope=record.scope), records=(record.key,))


def resolve(record):
    if record.source == "cpu" and record.target == "rvv" and record.corpus == "weft":
        from ..workloads.independent_vector import AUTHORS, BASELINE
        if record.kernel not in AUTHORS or record.reference != "Independent RVV / matrix implementation":
            raise ValueError(f"unmatched external comparison for {record.key}")
        return Trial("cpu", record.kernel, "vector-source/"+record.kernel, record.case, "rvv",
                     record.corpus, baseline=BASELINE, seed=0, device_model=record.device,
                     records=(record.key,), measurement=dict(
                         method="native",scope="operator",samples=1,warmup=1,paired_rounds=10,
                         cache="warm" if record.kernel.startswith("causal_") else "flush"))
    if record.source in ("cpu", "gpu"):
        if record.kernel == "moe_alignment" and record.corpus in ("mojo", "cutile"):
            return operator(record, "routes/" + record.corpus,
                            "torch" if record.source == "cpu" else "cutile")
        for module, studies in ((updates, updates.STUDIES),
                                (normalization_backward, normalization_backward.STUDIES),
                                (convolution_update, convolution_update.STUDIES),
                                (classification, classification.TASKS)):
            if (record.corpus, record.kernel) in studies:
                path = module.path(record.corpus, record.kernel)
                return operator(record, path, "torch" if record.source == "cpu" else record.corpus)
    if record.source == "cpu" and record.target == "mojo" and record.reference in native_cpu.REFERENCES:
        if record != native_cpu.source(record.kernel) or record.kernel not in native_cpu.OPERATORS:
            raise ValueError(f"inconsistent native CPU coordinate: {record.key}")
        return Trial("cpu", record.kernel, "native/" + record.kernel,
                     record.case, record.target, "native", seed=0,
                     baseline=native_cpu.REFERENCES[record.reference],
                     device_model=record.device, records=(record.key,),
                     measurement=dict(method="native", protocol="mojo_native",
                                      scope="operator", cache="warm",
                                      samples=7, warmup=0, paired_rounds=2))
    if record.source == "table5":
        from ..workloads.flashinfer import protocol
        comparison = protocol(record)
        return Trial("table5", record.kernel, "flashinfer/" + record.corpus,
                     record.case, record.target, record.corpus, seed=0,
                     baseline="flashinfer", device_model=record.device, records=(record.key,),
                     measurement=dict(protocol="cuda_external", method=comparison.clock,
                                      scope="operator", cache="flush", samples=100,
                                      warmup=25, paired_rounds=3))
    if ((record.source, record.corpus, record.kernel) in {
            ("gpu", "triton", "flaggems_batch_norm_training"),
            ("cpu", "mojo", "batch_norm_training")}):
        from dataclasses import replace
        host_entry = record.source == "cpu"
        if not record.case.startswith("B32-C64-S4096-fp16"):
            raise ValueError("unexpected batch normalization geometry")
        name = "eager" if host_entry else "cuda"
        row = operator(record, "training/" + name, "torch" if host_entry else "triton")
        return replace(row, case=name)
    if record.source == "cpu" and record.reference == "PyTorch CPU" and record.kernel in host.TASKS:
        return operator(record, host.path(record.kernel), "torch")
    if record.source == "riscv" and record.kernel in ROWS:
        return Trial("riscv", record.kernel, "rows/" + record.kernel, "single_core", "rvv", "ggml",
                     baseline="ggml", seed=3027, device_model=record.device, records=(record.key,),
                     measurement=dict(method="native", scope="operator", samples=1, warmup=0,
                                      cache="flush", paired_rounds=12))
    if record.source in ("cpu", "gpu", "mlu") and record.kernel in OPERATORS.get(record.corpus, ()):
        return operator(record, task_name(record.corpus, record.kernel), comparator(record.corpus, record.kernel))
    return None


def trials():
    from .mechanisms import history_pairs

    for record in catalog():
        trial = resolve(record)
        if trial is not None:
            yield trial
    yield from history_pairs(catalog())


def unbound():
    resolved = Counter(k for t in trials() for k in t.records)
    if any(n != 1 for n in resolved.values()):
        raise ValueError("a historical cell was scheduled more than once")
    return [record for record in catalog() if record.key not in resolved]

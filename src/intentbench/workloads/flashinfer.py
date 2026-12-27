"""The ten Table 5 workloads. Both exits use the same inputs and library call."""
from dataclasses import dataclass, replace
from functools import partial
from importlib.metadata import PackageNotFoundError, version

from ..harness.numerics import ToleranceOverride
from ..model import Case, EnvironmentUnavailable, Implementation, Workload
from ..source_support import functional_launch
from ..studies.archive import catalog
from . import submitted


@dataclass(frozen=True)
class Comparison:
    corpus: str
    kernel: str
    backend: str
    clock: str = "cuda_graph"

    @property
    def spec(self):
        if self.kernel == "moe_expert_projection":
            return submitted.Operator("expert_projection", "bfloat16", (4096, 4096, 14336, 8, 2), .05, .02)
        spec = submitted.OPERATORS[self.corpus][self.kernel]
        if self.backend == "paged":
            return replace(spec, author="paged_online_decode")
        return spec


COMPARISONS = {
    "rms_1e6": Comparison("triton", "rms_norm", "rmsnorm"),
    "silu": Comparison("cutile", "silu_and_mul", "silu_and_mul"),
    "fa": Comparison("triton", "flash_attention_forward", "fa2"),
    "gqa": Comparison("cutile", "dense_attention_forward", "fa2"),
    "moe4096_cudnn": Comparison("cutile", "moe_expert_projection", "cudnn", "cuda_event"),
    "rms_norm_Triton": Comparison("triton", "rms_norm", "rmsnorm"),
    "layer_norm_cuTile": Comparison("cutile", "layer_norm", "layernorm"),
    "flash_attention_forward_Triton": Comparison("triton", "flash_attention_forward", "fa3"),
    "dense_attention_forward_cuTile": Comparison("cutile", "dense_attention_forward", "fa3"),
    "decode": Comparison("triton", "splitk_paged_attention", "paged"),
}


def protocol(record):
    spec = COMPARISONS[record.corpus]
    if record.kernel != spec.kernel or record.reference != "FlashInfer":
        raise ValueError(f"Table 5 coordinate differs from the source: {record.key}")
    return spec


def register(suite):
    from .semantics import declare
    for name, spec in COMPARISONS.items():
        path = "flashinfer/" + name
        declare(path, spec.spec.dtype, dtypes=())
        suite.register(name=path, family="flashinfer", argument=name,
                       factory="intentbench.workloads.flashinfer:build",
                       implementations=("intent:triton", "intent:cutile", "flashinfer"),
                       default_baseline="flashinfer", oracle="intentbench.workloads.flashinfer:oracle")
    declare(DECODE_PAIR, "float16", dtypes=())
    suite.register(name=DECODE_PAIR, family="flashinfer", argument="decode_pair",
                   factory="intentbench.workloads.flashinfer:build",
                   implementations=tuple(p for t in ("triton", "cutile") for p in authors(t)) + ("flashinfer",),
                   default_baseline="flashinfer", oracle="intentbench.workloads.flashinfer:oracle")


DECODE_PAIR = "flashinfer/decode_pair"


def authors(target):
    return tuple(f"intent:{target}@{symbol}" for symbol in ("paged_decode", "paged_online_decode"))


def paired_decode_inputs(case, seed):
    """The paired library study drew one interleaved cache before splitting views."""
    import torch

    batch, heads, groups, depth, length, page, splits = COMPARISONS["decode"].spec.shape
    count = length // page
    torch.manual_seed(seed)
    q = torch.randn((batch, heads, depth), device="cuda", dtype=torch.float16)
    cache = torch.randn((batch * count, 2, page, groups, depth), device=q.device, dtype=q.dtype)
    k, v = (panel.contiguous() for panel in cache.unbind(1))
    opts = dict(device=q.device, dtype=torch.int32)
    table = torch.arange(batch * count, **opts)
    offsets = torch.arange(batch + 1, **opts) * count
    cuts = torch.arange(batch * splits + 1, **opts) * (count // splits)
    lengths = torch.full((batch,), length, **opts)
    return q, k, v, offsets, table, lengths, cuts, depth ** -.5


def inputs(comparison, case, seed):
    if comparison.backend != "cudnn":
        return submitted.inputs(comparison.corpus, comparison.spec, case, seed)
    import torch
    tokens, k, n, experts, top = comparison.spec.shape
    torch.manual_seed(seed)
    x = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(experts, n, k, device=x.device, dtype=x.dtype)
    expert = torch.arange(tokens * top, device=x.device) % experts
    offsets = torch.arange(experts + 1, device=x.device, dtype=torch.int32) * (tokens * top // experts)
    return x, offsets, torch.argsort(expert, stable=True).int(), w


def oracle(comparison, case, data):
    if comparison.backend != "cudnn":
        return submitted.oracle(comparison.spec, case, data)
    import torch
    x, _, routes, w = data
    top = routes.numel() // x.size(0)
    result = x.new_empty((routes.numel(), w.size(1)))
    # The original routes are assigned round-robin. Reconstruct the expert
    # directly from the output slot, independently of either packed path.
    for expert, weight in enumerate(w):
        index = torch.arange(expert, routes.numel(), w.size(0), device=x.device)
        result[index] = (x[index // top].float() @ weight.float().T).to(x.dtype)
    return result.view(x.size(0), top, -1)


def _prefill(fi, backend, data):
    import torch
    q, k, v, scale = data
    b, h, s, d = q.shape
    # Both native layouts are supplied ahead of timing, as in the survey.
    q, k, v = (t.transpose(1, 2).contiguous().flatten(0, 1) for t in (q, k, v))
    indptr = torch.arange(b + 1, device=q.device, dtype=torch.int32) * s
    workspace = torch.empty(128 << 20, device=q.device, dtype=torch.uint8)
    plan = fi.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD", backend=backend)
    plan.plan(indptr, indptr, h, k.size(1), d, causal=True, sm_scale=scale,
              q_data_type=q.dtype, kv_data_type=k.dtype)
    out = torch.empty_like(q)
    call = functional_launch(lambda: plan.run(q, k, v, out=out))
    call.result = lambda: out.view(b, s, h, d).transpose(1, 2)
    call.owners = (workspace, indptr, plan, q, k, v, out)
    return call


def _decode(fi, data):
    import torch
    q, k, v, offsets, indices, lengths, _, scale = data
    last = (lengths - 1) % k.size(1) + 1
    workspace = torch.empty(128 << 20, device=q.device, dtype=torch.uint8)
    plan = fi.BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="auto")
    plan.plan(offsets, indices, last, q.size(1), k.size(2), q.size(2), k.size(1),
              q_data_type=q.dtype, kv_data_type=k.dtype, sm_scale=scale)
    kv = torch.stack((k, v), 1)
    out = torch.empty_like(q)
    call = functional_launch(lambda: plan.run(q, kv, out=out))
    call.result = lambda: out
    call.owners = (workspace, offsets, indices, last, plan, kv, out)
    return call


def _projection(fi, data):
    import torch
    x, offsets, routes, w = data
    order = routes.long()
    top = routes.numel() // x.size(0)
    tokens = order // top
    packed = x.new_empty((routes.numel(), x.size(1)))
    projected = x.new_empty((routes.numel(), w.size(1)))
    out = torch.empty_like(projected)

    def launch():
        torch.index_select(x, 0, tokens, out=packed)
        fi.grouped_mm.grouped_mm_bf16(packed, w, offsets, out=projected)
        out.index_copy_(0, order, projected)
        return out.view(x.size(0), top, -1)

    return functional_launch(launch)


def library(comparison, case, data, env):
    try:
        installed = version("flashinfer-python")
    except PackageNotFoundError as e:
        raise EnvironmentUnavailable("Table 5 needs flashinfer-python 0.7.0.post1") from e
    if installed != "0.7.0.post1":
        raise EnvironmentUnavailable(f"Table 5 needs flashinfer-python 0.7.0.post1, found {installed}")
    import flashinfer as fi
    import torch

    backend = comparison.backend
    if backend in ("fa2", "fa3"):
        call = _prefill(fi, backend, data)
    elif backend == "paged":
        call = _decode(fi, data)
    elif backend == "cudnn":
        call = _projection(fi, data)
    elif backend == "rmsnorm":
        x, gain, _, eps = data
        out = torch.empty_like(x)
        call = functional_launch(lambda: fi.norm.rmsnorm(x, gain, eps=eps, out=out))
        call.result = lambda: out
    elif backend == "layernorm":
        x, gain, bias, _, eps = data
        gain, bias = gain.float(), bias.float()
        call = functional_launch(lambda: fi.norm.layernorm(x, gain, bias, eps=eps))
    elif backend == "silu_and_mul":
        x, = data
        out = torch.empty_like(x[..., :x.size(-1) // 2], memory_format=torch.contiguous_format)
        call = functional_launch(lambda: fi.activation.silu_and_mul(x, out=out))
        call.result = lambda: out
    else:
        raise ValueError(backend)
    call.device = env.device
    call.metadata.update(library="FlashInfer", library_version=installed, backend=backend,
                         reference_source="workloads/flashinfer.py")
    return call


def build(name):
    paired = name == "decode_pair"
    source = "decode" if paired else name
    comparison = COMPARISONS[source]
    spec = comparison.spec
    rows = [r for r in catalog() if r.source == "table5" and r.corpus == source]
    if {r.target for r in rows} != {"triton", "cutile"} or len({r.case for r in rows}) != 1:
        raise ValueError(f"missing exit or ambiguous shape for {name}")
    if paired:
        # The 7937 replay has its own input sequence and error bounds.
        # Historical coordinates retain their original runner settings.
        spec = replace(spec, atol=.02, rtol=.01)
        impl = {label: Implementation(label, partial(submitted.generated,
                replace(spec, author=label.partition("@")[2]), r.target))
                for r in rows for label in authors(r.target)}
    else:
        impl = {f"intent:{r.target}": Implementation(f"intent:{r.target}",
                partial(submitted.generated, spec, r.target)) for r in rows}
    impl["flashinfer"] = Implementation("flashinfer", partial(library, comparison))
    return Workload("flashinfer/" + name, [Case(rows[0].case)],
                    paired_decode_inputs if paired else partial(inputs, comparison), impl, family="flashinfer",
                    default_baseline="flashinfer", oracle=partial(oracle, comparison),
                    tolerance=ToleranceOverride(atol=spec.atol, rtol=spec.rtol,
                        allow_same_fallback=False, reason="Original full-output operator bounds"))

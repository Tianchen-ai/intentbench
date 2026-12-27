"""Fixed, source-specific operator comparisons, kept separate from size sweeps."""
from dataclasses import dataclass, replace
from functools import partial

from ..harness.numerics import ToleranceOverride
from ..intent_examples import load_intent_examples
from ..model import Case, EnvironmentUnavailable, Implementation, Workload
from ..studies.archive import catalog
from ..fixtures import attention_context


def allocating_host_entry(definition, data, env):
    """Invoke the allocating public entry, with its actual configuration and permissions."""
    import intentdsl
    from ..implementations.program import extract_intent_permissions, extract_intent_provenance

    if env.device != "cpu" or env.threads != 8:
        raise EnvironmentUnavailable("the x86 host-call comparison requires eight physical cores")
    cfg = env.options.get("compiler", {}).get("configuration")
    kernel = intentdsl.jit(definition, backend="mojo", library=env.compiler, configuration=cfg)
    call = eager_launch(kernel.run, data)
    call.metadata.update(author_program=definition.name)
    if cfg is not None:
        call.metadata["compiler_configuration"] = cfg
    call.provenance = lambda: extract_intent_provenance(kernel, None, env, "mojo")
    call.permissions = lambda: extract_intent_permissions(kernel, None, data, "mojo")
    return call


@dataclass(frozen=True)
class Operator:
    symbol: str
    dtype: str
    shape: tuple
    atol: float
    rtol: float = 0.
    eager: str | None = None
    author: str | None = None


HALF_MM = Operator("gemm", "float16", (4096, 4096, 14336), .01, .01, "matmul")
BATCH_MM = Operator("batched_gemm", "bfloat16", (32, 512, 1024, 512), .05, .02, "matmul")
SOFTMAX = Operator("softmax", "float16", (8192, 8192), .01, .01, "softmax")
CHUNKED = Operator("softmax", "bfloat16", (8192, 32768), .02, .01, "softmax")
LAYERNORM = Operator("layer_norm", "float16", (8192, 4096), .01, 0., "layer_norm")
LAYER_BF = Operator("layer_norm", "bfloat16", (8192, 4096), .02, .01, "layer_norm")
EMBED = Operator("embedding", "bfloat16", (32768, 4096, 8, 2048), 0., 0., "index_select")
RELU = Operator("relu", "float16", (8192, 4096), 0., 0., "relu")
SWIGLU = Operator("swiglu", "bfloat16", (8192, 14336), .02, .01, "swiglu")
SCAN = Operator("cumsum", "float32", (8192, 8192), .002, 1.e-5, "cumsum")
HIST = Operator("histogram", "float32", (8 * 1024 * 1024,), 0., 0., "histogram")

# A source is independent of the exit under test. In particular, a TileGym
# result and a Triton tutorial result for the same shape are separate trials.
OPERATORS = {
    "triton": {
        "fused_softmax": SOFTMAX, "layer_norm": LAYERNORM, "embedding_lookup": EMBED,
        "dense_gemm": HALF_MM, "swiglu": SWIGLU,
    },
    "cutile": {
        "relu": RELU, "swiglu": SWIGLU, "chunked_softmax": CHUNKED, "layer_norm": LAYER_BF,
        "batched_gemm": BATCH_MM, "dense_gemm": HALF_MM,
        "tilegym_dense_gemm": Operator("gemm", "bfloat16", (8192, 4096, 11008), .05, .02),
    },
    "mojo": {
        "fused_softmax": SOFTMAX, "chunked_softmax": CHUNKED, "relu": RELU,
        "swiglu": SWIGLU, "layer_norm_f16": LAYERNORM, "layer_norm_bf16": LAYER_BF,
        "embedding_lookup": EMBED, "dense_gemm": HALF_MM, "batched_gemm": BATCH_MM,
        "tilegym_dense_gemm": Operator("gemm", "bfloat16", (8192, 4096, 11008), .05, .02, "matmul"),
        "flaggems_cumsum": SCAN, "histogram": HIST,
    },
    "bangc": {
        "fused_softmax": Operator("softmax", "float16", (8192, 8192), .01, .01, author="softmax_exp2"),
        "dense_gemm": HALF_MM, "relu": RELU,
        "jagged_mean": Operator("jagged_mean", "float32", (512, 128, 128), 2.e-5, 1.e-5),
        "causal_attention_f32": Operator("online_attention_f32", "float32", (8, 128, 32), .0002, .00001),
        "causal_linear_attention_f32": Operator("causal_linear_attention", "float32", (8, 128, 32),
                                                .0002, .00001, author="linear_attention_scan"),
        "flaggems_triangular_solve": Operator("lower_triangular_solve", "float32", (4096, 16), .0001, .0001),
        "mamba_state_passing": Operator("state_passing", "float32", (1, 8, 32, 8192), 1.e-5, 1.e-5),
        "mamba_chunk_scan": Operator("mamba_chunk_scan", "bfloat16", (1, 2048, 32, 64, 8, 128, 256), .1, .05),
        "paged_gqa_decode": Operator("paged_decode", "float16", (16, 32, 8, 128, 8192, 16, 8), .05, .05),
        "mamba_chunk_state": Operator("mamba_chunk_state", "bfloat16", (1, 2048, 32, 64, 8, 128, 256), .02, .02),
        "chunk_gated_delta": Operator("chunk_gated_delta", "bfloat16", (2, 2048, 8, 128), .1, .05),
        "recurrent_gated_delta": Operator("gated_delta", "bfloat16", (2, 2048, 8, 128), .1, .05),
    },
}
# The upstream implementation, not the selected code generator, determines
# the capture policy and the reference executable.
GPU_EXTRA = {
    "triton": {
        "flaggems_max_pool2d_with_indices": Operator("max_pool2d_with_indices", "float16", (8, 32, 128, 128), 0.),
        "qkv_projection_pipeline": Operator("qkv_projection", "float16", (4096, 4096, 4096), .02, .01),
        "grouped_gemm": Operator("ragged_gemm", "float16", ((1024,) * 8, 4096, 14336), .02, .01),
        "flaggems_addcmul": Operator("addcmul", "bfloat16", (64, 128, 4096), .02, .01),
        "flaggems_cumsum": SCAN,
        "flaggems_embedding_lookup": EMBED,
        "flaggems_logsumexp": Operator("row_logsumexp", "float32", (8192, 8192), .0001, .00001),
        "flaggems_roll": Operator("roll_forward", "float16", (8192, 4096), 0.),
        "flaggems_transpose_copy": Operator("transpose_axes", "float16", (4093, 8191), 0.),
        "flaggems_triangular_solve": OPERATORS["bangc"]["flaggems_triangular_solve"],
        "flash_layer_norm": LAYER_BF,
        "fused_add_rms_norm": Operator("fused_add_rms_norm", "bfloat16", (8192, 4096), .02, .01),
        "rms_norm": Operator("rms_norm", "bfloat16", (8192, 4096), .02, .01),
        "xformers_rms_norm": Operator("rms_norm", "bfloat16", (8192, 4096), .02, .01),
        "index_select": Operator("strided_selection", "float16", (65536, 32768, 4096), 0., author="embedding"),
        "flaggems_histogram": HIST,
        "causal_conv1d": Operator("causal_convolution", "bfloat16", (4, 4096, 4096, 4), .05, .05),
        "flaggems_conv1d": Operator("conv1d_same", "float16", (64, 16384, 5), .02, .01),
        "rotary_embedding": Operator("rotary_embedding", "bfloat16", (4, 4096, 32, 128), .005, .05),
        "rope_qk": Operator("rope", "float16", (4, 4096, 32, 8, 128), .002, .002),
        "jagged_mean": OPERATORS["bangc"]["jagged_mean"],
        "mamba_chunk_state": OPERATORS["bangc"]["mamba_chunk_state"],
        "mamba_chunk_scan": OPERATORS["bangc"]["mamba_chunk_scan"],
        "paged_gqa_decode": replace(OPERATORS["bangc"]["paged_gqa_decode"], author="paged_online_decode"),
        "splitk_paged_attention": Operator("paged_decode", "float16", (16, 32, 8, 128, 8192, 16, 8), .10, .05,
                                           author="splitk_paged_online_decode"),
        "mamba_state_passing": OPERATORS["bangc"]["mamba_state_passing"],
        "flash_attention_forward": Operator("attention", "float16", (4, 32, 32, 4096, 128), .02, .02, author="online_attention"),
        "moe_expert_projection": Operator("expert_projection", "bfloat16", (2048, 4096, 14336, 8, 2), .1, .05),
        "moe_splitk_expert_projection": Operator("expert_projection", "bfloat16", (2048, 4096, 14336, 8, 2), 2.5, .05),
    },
    "cutile": {
        "grouped_gemm": Operator("ragged_gemm", "bfloat16", ((256, 512, 1024, 2048), 4096, 4096), .05, .02),
        "moe_expert_projection": Operator("expert_projection", "bfloat16", (4096, 4096, 14336, 8, 2), .05, .02),
        "dropout": Operator("dropout", "float16", (8192, 4096), 0.),
        "sliding_window_attention": Operator("sliding_window_attention", "float16",
                                             (2, 32, 8, 4096, 128, 1024), .05, .02,
                                             author="online_window_attention"),
        "grouped_flash_decode": Operator("grouped_flash_decode", "bfloat16",
                                         (8, 32, 8, 8192, 128), .1, .05),
        "gelu": Operator("gelu_tanh", "float16", (8192, 4096), .01, .01),
        "geglu": Operator("packed_geglu", "float16", (4096, 28672), .02, .01),
        "rope_qk": Operator("rope", "bfloat16", (2, 4096, 32, 8, 128), .02, .01),
        "silu_and_mul": Operator("packed_swiglu", "bfloat16", (4096, 28672), .02, .01),
        "rms_norm": Operator("rms_norm", "bfloat16", (8192, 4096), .02, .01),
        "chunk_gated_delta": OPERATORS["bangc"]["chunk_gated_delta"],
        "recurrent_gated_delta": OPERATORS["bangc"]["recurrent_gated_delta"],
        # Both source drivers select a causal region fold with four queries
        # sharing one K/V head. Keep the attention inputs and independent oracle.
        "dense_attention_forward": Operator("attention", "bfloat16", (2, 32, 8, 4096, 128), .05, .02,
                                            author="online_grouped_causal"),
        "official_fmha": Operator("attention", "float16", (4, 32, 8, 4096, 128), .05, .02,
                                  author="online_grouped_causal"),
    },
}
# These historical programs summarized aligned intervals with region_fold.
# Preserve the dense formulations under their original symbols for a
# separate author comparison, including both sets of rounding boundaries.
INTERVAL_AUTHORS = {
    "flash_varlen_gqa_prefill": ("interval_grouped_causal", (4, 2, 32, (128, 97))),
    "block_causal_attention": ("paired_block_fold", (1, 256, 4, 32)),
    "varlen_block_causal_attention": ("interval_paired_block_fold", ((256, 128), 4, 32)),
}
INTERVAL_ARMS = ("intent:mojo@dense", "intent:mojo@fold")

for _symbol, _parameters in attention_context.SHAPES.items():
    if _symbol != "merge_context":
        _fn = {"splitk_mla_decode": "absorbed_mla_decode",
               "paged_mla_decode_partials": "paged_mla_decode"}.get(_symbol, _symbol)
        _author = INTERVAL_AUTHORS[_symbol][0] if _symbol in INTERVAL_AUTHORS else None
        _author = {
            "gemma_decode": "windowed_gemma_decode",
            "mla_prefill": "online_latent_prefill",
            "absorbed_mla_decode": "online_latent_decode",
            "splitk_mla_decode": "online_splitk_mla_decode",
            "paged_mla_decode": "paged_latent_fold",
            "paged_mla_decode_partials": "paged_latent_split",
            # The submitted program merged selected blocks for each
            # query group and split, then combined FP32 log2 summaries.
            "block_sparse_gqa_decode": "online_block_sparse_gqa_decode",
        }.get(_symbol, _author)
        OPERATORS["mojo"][_symbol] = Operator(_symbol, *_parameters, eager=_fn, author=_author)
    if _symbol in ("merge_context", "attention_sink_prefill", "attention_sink_decode",
                   "gemma_decode", "mla_prefill", "absorbed_mla_decode", "splitk_mla_decode"):
        _name = "splitk_attention_reduce" if _symbol == "merge_context" else _symbol
        # Restore the submitted tiled reductions while retaining the dense
        # authors for separate decomposition experiments.
        _gpu_author = {
            # The submitted partials are BF16 with log2 masses. The
            # independent merge permits SFU exp2 and one reciprocal.
            "merge_context": "merge_context_exp2",
            "mla_prefill": "online_latent_prefill",
            "absorbed_mla_decode": "online_latent_decode",
            "splitk_mla_decode": "online_splitk_mla_decode",
            "gemma_decode": "windowed_gemma_decode",
            "attention_sink_prefill": "online_sink_prefill",
        }.get(_symbol)
        GPU_EXTRA["cutile"][_name] = Operator(_symbol, *_parameters, author=_gpu_author)

OPERATORS["mojo"].update({
    "splitk_paged_gqa_decode": Operator("splitk_paged_gqa_decode", "float16", (16, 32, 8, 128, 8192, 16, 8),
                                        .1, .05, "paged_gqa_decode_bf16"),
    "paged_gqa_decode": Operator("paged_decode", "float16", (16, 32, 8, 128, 8192, 16, 8),
                                 .05, .05, "paged_gqa_decode"),
    "geglu_tanh": Operator("geglu_tanh", "float16", (4096, 28672), .02, .01, "geglu_tanh"),
    "grouped_gemm_backward": Operator("grouped_weight_gradient", "float16", (3840, 4096),
                                      .05, .02, "ragged_grouped_gemm_backward_weight"),
    "mxfp8_gemm": Operator("fp8_gemm", "float8_e4m3fn", (4096, 4096, 14336, 32),
                            1., .02, "block_scaled_matmul"),
    "moe_expert_projection": Operator("expert_projection", "bfloat16", (2048, 4096, 14336, 8, 2),
                                      .1, .05, "routed_expert_projection_bf16"),
    "grouped_flash_decode": Operator("grouped_flash_decode", "bfloat16", (8, 32, 8, 8192, 128),
                                     .1, .05, "grouped_flash_decode"),
    "sliding_window_gqa_prefill": Operator("sliding_window_attention", "float16",
                                            (2, 32, 8, 4096, 128, 1024), .05, .02, "sliding_window_gqa_prefill"),
})
for _source, _tasks in GPU_EXTRA.items():
    OPERATORS[_source].update(_tasks)


BASELINES = {"triton": "triton", "cutile": "cutile", "mojo": "torch", "bangc": "cnnl"}


def task_name(source, kernel):
    return f"operators/{source}/{kernel}"


def comparator(source, kernel):
    if source == "bangc":
        return {"relu": "cnnl", "fused_softmax": "cnnl", "dense_gemm": "cnnl",
                "causal_attention_f32": "cnnl:extra", "mamba_state_passing": "cnnl",
                "paged_gqa_decode": "tmo"}.get(kernel)
    return BASELINES[source]


def coordinates(source, kernel):
    rows = [r for r in catalog() if r.corpus == source and r.kernel == kernel
            and r.source in ("gpu", "cpu", "mlu")]
    cases = {r.case for r in rows}
    if len(cases) != 1:
        raise ValueError(f"ambiguous registered operator {source}/{kernel}: {cases}")
    return cases.pop(), sorted({r.target for r in rows})


GROUPED_FORWARD = ("dense_attention_forward", "official_fmha")
LATENT_FORWARD = ("absorbed_mla_decode", "splitk_mla_decode", "mla_prefill")
WINDOW_FORWARD = ("gemma_decode", "sliding_window_attention")
SINK_FORWARD = ("attention_sink_prefill",)
PAGED_FORWARD = ("paged_gqa_decode", "splitk_paged_attention")
SEEDED_FORWARD = ("mamba_chunk_scan",)
PAGED_BF16 = ("splitk_paged_gqa_decode", "splitk_paged_online_decode")
HOST_SPLIT_FORWARD = LATENT_FORWARD + (
    "paged_mla_decode", "paged_mla_decode_partials", "gemma_decode", "block_sparse_gqa_decode")


def forward_authors(name, target, source=None):
    source = source or ("mojo" if target == "mojo" else "cutile")
    spec = OPERATORS[source][name]
    authors = (spec.symbol, spec.author)
    if source == "triton" and name in SEEDED_FORWARD:
        # Keep the post-add in the historical entry. A nonzero initial
        # accumulator can round differently at each matrix update.
        authors = (spec.symbol, "seeded_chunk_scan")
    if (source, name) == ("triton", "splitk_paged_attention"):
        # Cross decomposition and split publication separately. The two FP16
        # controls have FP32 partials and keep the old result protocol.
        authors = (*PAGED_BF16, "paged_decode", "paged_online_decode")
    return tuple(f"intent:{target}@{author}" for author in authors)


def register(suite):
    from .semantics import declare

    for name in INTERVAL_AUTHORS:
        path = "decomposition/" + name
        declare(path, "float16", dtypes=())
        suite.register(name=path, family="decomposition", argument=name,
                       factory="intentbench.workloads.submitted:interval_pair",
                       implementations=INTERVAL_ARMS, default_baseline=INTERVAL_ARMS[0],
                       oracle="intentbench.workloads.submitted:oracle")

    for source, group in OPERATORS.items():
        for name, spec in group.items():
            path = task_name(source, name)
            declare(path, spec.dtype, dtypes=())
            _, exits = coordinates(source, name)
            baseline = comparator(source, name)
            suite.register(
                name=path, family="operators", argument=source + "/" + name,
                factory="intentbench.workloads.submitted:build",
                implementations=tuple(f"intent:{t}" for t in exits) + ((baseline,) if baseline else ()),
                default_baseline=baseline, oracle="intentbench.workloads.submitted:oracle",
            )
    for source, names in (("cutile", GROUPED_FORWARD + LATENT_FORWARD + WINDOW_FORWARD + SINK_FORWARD),
                          ("triton", PAGED_FORWARD + SEEDED_FORWARD),
                          ("mojo", HOST_SPLIT_FORWARD)):
        for name in names:
            key = name if source == "cutile" else source + "/" + name
            path = "decomposition/" + key
            declare(path, OPERATORS[source][name].dtype, dtypes=())
            _, exits = coordinates(source, name)
            baseline = comparator(source, name)
            suite.register(name=path, family="decomposition", argument=key,
                           factory="intentbench.workloads.submitted:grouped_pair",
                           implementations=tuple(p for t in exits for p in forward_authors(name, t, source)) + (baseline,),
                           default_baseline=baseline, oracle="intentbench.workloads.submitted:oracle")


def inputs(source, spec, case, seed):
    import torch

    torch.manual_seed(seed)
    device = "cuda" if source in ("triton", "cutile") else "cpu"
    dtype = getattr(torch, spec.dtype)
    rand = lambda *dims: torch.randn(dims, dtype=dtype, device=device)
    shape = spec.shape
    if spec.symbol in attention_context.SHAPES:
        return attention_context.tensors(source, spec, rand, device)
    if spec.symbol == "grouped_weight_gradient":
        return rand(*shape), rand(*shape), torch.tensor([0, 256, 768, 1792, 3840], dtype=torch.int32)
    if spec.symbol == "geglu_tanh":
        return (rand(*shape),)
    if spec.symbol == "fp8_gemm":
        m, k, n, width = shape
        def encode(rows):
            v = torch.randn(rows, k).view(rows, k // width, width)
            scales = (v.abs().amax(-1) / 448).clamp_min(1.e-12).log2().ceil().exp2()
            return ((v / scales[..., None]).to(dtype).flatten(1),
                    scales.to(torch.float8_e8m0fnu).view(torch.uint8))
        left, ls = encode(m)
        right, rs = encode(n)
        return left.view(m, k//width, width), ls, right.T.view(k//width, width, n), rs.T
    if spec.symbol == "qkv_projection":
        m, k, n = shape
        return rand(m, k), torch.stack([rand(k, n) for _ in range(3)])
    if spec.symbol == "ragged_gemm":
        from itertools import accumulate
        rows, k, n = shape
        offsets = torch.tensor([0, *accumulate(rows)], dtype=torch.int32, device=device)
        if source == "cutile":
            return torch.cat([rand(m, k) for m in rows]), offsets, torch.stack([rand(k, n) for _ in rows])
        return rand(sum(rows), k), offsets, rand(len(rows), k, n)
    if spec.symbol == "expert_projection":
        tokens, hidden, output, experts, top = shape
        x, weight = rand(tokens, hidden), rand(experts, output, hidden)
        if source == "cutile":
            ids = torch.arange(tokens * top, device=device) % experts
        else:
            rows = torch.arange(tokens, device=device)[:, None]
            ids = ((rows + torch.arange(top, device=device)) % experts).reshape(-1)
        routes = ids.argsort(stable=True).int()
        offsets = torch.zeros(experts + 1, device=device, dtype=torch.int32)
        offsets[1:] = ids.bincount(minlength=experts).cumsum(0).int()
        return x, offsets, routes, weight
    if spec.symbol == "dropout":
        seed32 = (12345 * 2654435761) & 0xffffffff
        if seed32 >= 2**31:
            seed32 -= 2**32
        return rand(*shape), seed32, .1, 1. / .9
    if spec.symbol in ("sliding_window_attention", "grouped_flash_decode"):
        b, heads, kv, length, d, *window = shape
        q = rand(b, heads, length if window else 1, d)
        return q, rand(b, kv, length, d), rand(b, kv, length, d), d ** -.5, *window
    if spec.symbol == "strided_selection":
        rows, n, width = shape
        return rand(rows, width), torch.arange(0, n * 2, 2, dtype=torch.int64, device=device)
    if spec.symbol == "causal_convolution":
        b, c, n, w = shape
        return rand(b, n, c).transpose(1, 2), rand(c, w), rand(c)
    if spec.symbol == "conv1d_same":
        b, n, w = shape
        return rand(b, n), rand(w)
    if spec.symbol in ("rotary_embedding", "rope"):
        batch, seq, heads, *rest = shape
        d = rest[-1]
        if spec.symbol == "rotary_embedding":
            arrays = (rand(batch, seq, heads, d),)
        else:
            arrays = (rand(batch, heads, seq, d), rand(batch, rest[0], seq, d))
            if source == "cutile":
                return (*arrays, rand(1, seq, d), rand(1, seq, d))
        pos = torch.arange(seq, dtype=torch.float32, device=device)
        inv = 1. / (10000 ** (torch.arange(0, d, 2, dtype=torch.float32, device=device) / d))
        phase = torch.outer(pos, inv)
        if spec.symbol == "rotary_embedding":
            return (*arrays, phase.cos(), phase.sin())
        phase = torch.cat((phase, phase), dim=1).unsqueeze(0)
        return (*arrays, phase.cos().to(dtype), phase.sin().to(dtype))
    if spec.symbol == "attention":
        batch, heads, kv_heads, tokens, width = shape
        q = rand(batch, heads, tokens, width)
        k = rand(batch, kv_heads, tokens, width)
        return q, k, rand(*k.shape), width ** -.5
    if spec.symbol == "addcmul":
        return rand(*shape), rand(*shape[:-1]), rand(*shape[:-1])
    if spec.symbol == "rms_norm":
        eps = 1.e-5 if source == "cutile" else 1.e-6
        return rand(*shape), rand(shape[-1]), 1. / shape[-1], eps
    if spec.symbol == "fused_add_rms_norm":
        return rand(*shape), rand(*shape), rand(shape[-1]), 1. / shape[-1], 1.e-6, 0.
    if spec.symbol in ("online_attention_f32", "causal_linear_attention"):
        q, k, v = rand(*shape), rand(*shape), rand(*shape)
        return (q, k, v, shape[-1] ** -.5) if spec.symbol == "online_attention_f32" else (q, k, v)
    if spec.symbol in ("gated_delta", "chunk_gated_delta"):
        q, k, v = (rand(*shape) * .1 for _ in range(3))
        gate = -torch.rand(shape[:-1], dtype=dtype, device=device) * .5
        beta = torch.sigmoid(torch.randn_like(gate))
        return q, k, v, gate, beta, shape[-1] ** -.5
    if spec.symbol in ("paged_decode", "splitk_paged_gqa_decode"):
        b, h, kv, d, length, width, splits = shape
        pages = b * (length // width)
        q = rand(b, h, d)
        k, v = rand(pages, width, kv, d), rand(pages, width, kv, d)
        index = torch.arange(pages, device=device, dtype=torch.int32)
        offsets = torch.arange(0, pages + 1, length // width, device=device, dtype=torch.int32)
        cuts = torch.arange(0, pages + 1, length // width // splits, device=device, dtype=torch.int32)
        lengths = torch.full((b,), length, device=device, dtype=torch.int32)
        return q, k, v, offsets, index, lengths, cuts, d ** -.5
    if spec.symbol == "mamba_chunk_scan":
        b, length, h, d, g, n, width = shape
        chunks = length // width
        x, basis = rand(b, length, h, d), rand(b, length, g, n)
        cb = rand(b, chunks, g, width, width) * .01
        dt = torch.rand((b, h, chunks, width), device=device, dtype=torch.float32) * .01
        decay = -torch.rand_like(dt).cumsum(-1) * .01
        previous = torch.randn((b, chunks, h, d, n), device=device, dtype=torch.float32) * .01
        residual = torch.randn((h,), device=device, dtype=torch.float32) * .01
        return cb, x, dt, decay, basis, previous, residual
    if spec.symbol == "mamba_chunk_state":
        b, length, h, d, g, n, width = shape
        x, basis = rand(b, length, h, d), rand(b, length, g, n)
        dt = torch.rand((b, h, length // width, width), dtype=torch.float32, device=device) * .01
        decay = -torch.rand_like(dt).cumsum(-1) * .01
        return basis, x, dt, decay
    if spec.symbol == "state_passing":
        b, chunks, h, d = shape
        return (rand(*shape) * .01, -torch.rand((b, h, chunks), device=device) * .1,
                torch.zeros((b, h, d), device=device))
    if spec.symbol == "lower_triangular_solve":
        b, n = shape
        lower = rand(b, n, n).tril()
        lower.diagonal(dim1=-2, dim2=-1).add_(2.)
        return lower, rand(b, n)
    if spec.symbol == "jagged_mean":
        b, d, stride = shape
        lengths = torch.arange(b, dtype=torch.int32, device=device) % stride + 1
        offsets = torch.zeros(b + 1, dtype=torch.int32, device=device)
        offsets[1:] = torch.cumsum(lengths, 0)
        return rand(int(offsets[-1]), d), offsets
    if spec.symbol in ("gemm", "batched_gemm"):
        *batch, m, k, n = shape
        return rand(*batch, m, k), rand(*batch, k, n)
    if spec.symbol == "embedding":
        v, d, b, s = shape
        table = rand(v, d)
        ids = torch.randint(0, v, (b, s), dtype=torch.int64, device=device)
        return table, ids.reshape(-1) if source == "mojo" else ids
    if spec.symbol == "histogram":
        return (torch.randint(0, 256, shape, dtype=torch.int32, device=device).float(),)
    x = rand(*shape)
    if spec.symbol == "layer_norm":
        return x, rand(shape[-1]), rand(shape[-1]), 1. / shape[-1], 1.e-5
    if spec.symbol == "swiglu":
        return x, rand(*shape)
    return (x,)


def oracle(spec, case, data, *, ideal=False):
    import torch
    from torch.nn import functional as F

    x = data[0]
    fn = spec.symbol
    if fn in attention_context.SHAPES:
        return attention_context.probabilities(fn, data)
    if fn == "max_pool2d_with_indices":
        from ..references.algebra import evaluate
        return evaluate("flaggems_max_pool2d_with_indices", data)
    if fn == "qkv_projection":
        return tuple((x.float() @ w.float()).to(x.dtype) for w in data[1])
    if fn == "ragged_gemm":
        _, offsets, banks = data
        groups = x.split(offsets.diff().tolist(), dim=0)
        return torch.cat([(a.float() @ w.float()).to(x.dtype)
                          for a, w in zip(groups, banks, strict=True)])
    if fn == "expert_projection":
        _, offsets, routes, w = data
        top = routes.numel() // len(x)
        # Apply the independent dense product in each expert, reconstructing
        # the token/output slot directly from the routing permutation.
        result = x.new_empty((routes.numel(), w.size(1)))
        bounds = offsets.tolist()
        for expert, lo in enumerate(bounds[:-1]):
            slot = routes[lo:bounds[expert+1]].long()
            result[slot] = (x[slot // top].float() @ w[expert].float().T).to(x.dtype)
        return result.view(len(x), top, -1)
    if fn == "dropout":
        from ..references.pytorch_cpu import dropout
        return dropout(*data)
    if fn in ("grouped_flash_decode", "sliding_window_attention"):
        q, k, v, scale, *window = data
        group = q.size(1) // k.size(1)
        out = torch.empty_like(q)
        # Direct probabilities, without split-K workspaces or a fused
        # attention library. Bound the score plane by a query panel.
        for head in range(k.size(1)):
            hs = slice(head * group, (head + 1) * group)
            kt = k[:, head:head+1].float().transpose(-1, -2)
            values = v[:, head:head+1].float()
            for i in range(0, q.size(2), 256):
                query = q[:, hs, i:i+256].float()
                scores = (query @ kt) * scale
                if window:
                    dist = (i + torch.arange(query.size(2), device=q.device))[:, None] - torch.arange(
                        k.size(2), device=q.device)
                    scores.masked_fill_((dist < 0) | (dist >= window[0]), -torch.inf)
                out[:, hs, i:i+256] = scores.softmax(-1) @ values
        return out
    if fn == "strided_selection":
        return x.index_select(0, data[1])
    if fn == "grouped_weight_gradient":
        x, dy, offsets = data
        spans = offsets.diff().tolist()
        return torch.stack([(a.double().T @ b.double()).half()
                            for a, b in zip(x.split(spans), dy.split(spans), strict=True)])
    if fn == "fp8_gemm":
        a, sa, b, sb = data
        x = torch.ldexp(a.double(), sa.int()[..., None] - 127)
        w = torch.ldexp(b.double(), sb.int()[:, None, :] - 127)
        return torch.tensordot(x, w, dims=([1, 2], [0, 1])).float()
    if fn in ("packed_geglu", "geglu_tanh"):
        a, b = x.float().chunk(2, -1)
        return (a * F.gelu(b, approximate="tanh")).to(x.dtype)
    if fn == "conv1d_same":
        y = F.conv1d(x.float().unsqueeze(1), data[1].float()[None, None], padding="same")
        return y.squeeze(1).to(x.dtype)
    if fn == "causal_convolution":
        _, w, bias = data
        extended = F.pad(x.float(), (w.size(1) - 1, 0))
        y = F.conv1d(extended, w.float().unsqueeze(1), bias.float(), groups=x.size(1))
        return F.silu(y).to(x.dtype)
    if fn == "rotary_embedding":
        _, cosine, sine = data
        a, b = x.float().chunk(2, -1)
        c, s = cosine[:, None], sine[:, None]
        return torch.cat((a * c - b * s, b * c + a * s), -1).to(x.dtype)
    if fn == "rope":
        q, k, cosine, sine = data
        c, s = cosine[..., :q.size(-1) // 2], sine[..., :q.size(-1) // 2]
        def rotate(z):
            lo, hi = z.chunk(2, -1)
            return torch.cat((lo * c - hi * s, hi * c + lo * s), -1)
        return rotate(q), rotate(k)
    if fn == "roll_forward":
        return x.roll(-1, 0)
    if fn == "addcmul":
        return data[2][..., None] + x * data[1][..., None]
    if fn == "transpose_axes":
        return x.T
    if fn == "row_logsumexp":
        return torch.logsumexp(x, dim=-1)
    if fn == "gelu_tanh":
        return F.gelu(x.float(), approximate="tanh").to(x.dtype)
    if fn == "packed_swiglu":
        a, b = x.float().chunk(2, -1)
        return (F.silu(a) * b).to(x.dtype)
    if fn == "rms_norm":
        return F.rms_norm(x.float(), (x.shape[-1],), data[1].float(), data[3]).to(x.dtype)
    if fn == "fused_add_rms_norm":
        summed = x + data[1]
        normalized = F.rms_norm(summed.float(), (x.shape[-1],), data[2].float() + data[5], data[4])
        return normalized.to(x.dtype), summed
    if fn == "attention":
        q, k, v, scale = data
        # Form the exact causal mask one query panel at a time. Keep KV heads
        # shared in the inputs, avoiding a quadratic materialized workspace.
        out = torch.empty_like(q)
        pos = torch.arange(k.size(-2), device=q.device)
        group = q.size(1) // k.size(1)
        for b in range(q.size(0)):
            keys = k[b].float().transpose(-2, -1)
            values = v[b].float()
            for start in range(0, q.size(-2), 128):
                qpart = q[b, :, start:start + 128].float()
                rows = qpart.size(1)
                score = (qpart.unflatten(0, (-1, group)) @ keys[:, None]) * scale
                score.masked_fill_(pos[None, :] > pos[start:start + rows, None], -torch.inf)
                result = score.softmax(-1) @ values[:, None]
                out[b, :, start:start + rows].copy_(result.flatten(0, 1))
        return out
    if fn in ("paged_decode", "splitk_paged_gqa_decode"):
        q, k, v, offsets, pages, lengths, _, scale = data
        answers = []
        for b in range(q.size(0)):
            index = pages[offsets[b]:offsets[b + 1]].long()
            cache = [x.index_select(0, index).flatten(0, 1)[:lengths[b]].double() for x in (k, v)]
            queries = q[b].double().unflatten(0, (k.size(2), -1))
            weights = (torch.einsum("hqd,thd->hqt", queries, cache[0]) * scale).softmax(-1)
            answers.append(torch.einsum("hqt,thd->hqd", weights, cache[1]).flatten(0, 1))
        dtype = torch.bfloat16 if fn == "splitk_paged_gqa_decode" else q.dtype
        return torch.stack(answers).to(torch.float64 if ideal else dtype)
    if fn == "mamba_chunk_scan":
        from ..references.state_space import chunk_scan
        return chunk_scan(*data)
    if fn == "state_passing":
        state = data[2]
        incoming = []
        for t in range(x.shape[1]):
            incoming.append(state)
            state = data[1][:, :, t].exp()[..., None] * state + x[:, t]
        return torch.stack(incoming, dim=1), state
    if fn == "lower_triangular_solve":
        return torch.linalg.solve_triangular(x, data[1][..., None], upper=False).squeeze(-1)
    if fn == "online_attention_f32":
        q, k, v, scale = data
        logits = q @ k.transpose(-2, -1) * scale
        mask = torch.ones(logits.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
        return logits.masked_fill(mask, -torch.inf).softmax(-1) @ v
    if fn == "causal_linear_attention":
        q, k, v = data
        return (q @ k.transpose(-1, -2)).tril() @ v, k.transpose(-1, -2) @ v
    if fn in ("gated_delta", "chunk_gated_delta", "mamba_chunk_state", "jagged_mean"):
        from ..references import pytorch_cpu as definitions
        return {"gated_delta": definitions.recurrent_gated_delta_fwd,
                "chunk_gated_delta": definitions.recurrent_gated_delta_fwd,
                "mamba_chunk_state": definitions.mamba_chunk_state_bf16_fwd,
                "jagged_mean": definitions.jagged_mean}[fn](*data)
    if fn == "embedding":
        return F.embedding(data[1], x)
    if fn == "histogram":
        bins = torch.zeros(256, dtype=torch.int32, device=x.device)
        return bins.scatter_add_(0, x.long(), torch.ones_like(x, dtype=torch.int32))
    if fn == "relu":
        return torch.relu(x)
    if fn == "cumsum":
        return torch.cumsum(x, -1, dtype=torch.float64).to(x.dtype)

    def arithmetic(a):
        return a if a.dtype == torch.float64 else a.float()

    v = arithmetic(x)
    if fn in ("gemm", "batched_gemm"):
        y = torch.matmul(v, arithmetic(data[1]))
    elif fn == "layer_norm":
        y = F.layer_norm(v, (v.shape[-1],), arithmetic(data[1]), arithmetic(data[2]), data[4])
    elif fn == "swiglu":
        y = F.silu(v) * arithmetic(data[1])
    elif fn == "softmax":
        y = F.softmax(v, dim=-1)
    else:
        raise ValueError(fn)
    return y.to(x.dtype)


def eager_launch(function, args):
    from ..source_support import functional_launch

    c = functional_launch(lambda: function(*args))
    c.scopes = ("host_call",)
    c.metadata.update(timing_boundary="host_entry_with_allocation")
    c.owners = args
    return c


def generated(spec, target, case, data, env):
    from ..implementations.program import bind_definition, extract_intent_provenance, extract_intent_permissions

    symbol = spec.author or spec.symbol
    definition = getattr(load_intent_examples(env), symbol)
    if target == "mojo":
        import intentdsl

        if env.threads != 8:
            raise EnvironmentUnavailable("the x86 host-call comparison requires eight physical cores")
        if spec.symbol in ("gemma_decode", "flash_attention_backward", "paged_decode", "block_sparse_gqa_decode",
                           "sparse_mla_backward"):
            # Original host call preallocates both partials and the destination.
            prepared = bind_definition(definition, target, data, env, env.device, author_program=symbol)
            prepared.scopes = ("host_call",)
            prepared.metadata.update(timing_boundary="host_entry_split_workspace",
                                     allocation_policy="preallocated_output_and_partials")
            return prepared
        cfg = env.options.get("compiler", {}).get("configuration")
        kernel = intentdsl.jit(definition, backend=target, library=env.compiler, configuration=cfg)
        explicit_outputs = None
        if spec.symbol == "barrier_option_paths":
            import torch

            # Scalar-only inputs. Device choice and output allocation belong to this host call.
            call = eager_launch(lambda *xs: kernel(*xs, outputs=torch.empty(262144, dtype=torch.float32)), data)
            explicit_outputs = call.result
        elif spec.symbol in ("grouped_weight_gradient", "geglu_tanh"):
            out = preallocated(spec.symbol, data)
            call = eager_launch(kernel, (*data, out))
            call.result = lambda: out
            explicit_outputs = call.result
            call.metadata.update(timing_boundary="host_entry_preallocated")
        elif spec.symbol == "attention_sink_decode":
            call = eager_launch(lambda *args: kernel.run(*args).reshape(len(args[0]), 1, -1), data)
        else:
            call = eager_launch(kernel.run, data)
        if cfg is not None:
            call.metadata["compiler_configuration"] = cfg
        call.metadata.update(author_program=symbol)
        if env.options.get("record_projection_work"):
            from ..studies.projections import projection_selection
            call.tuning_report = lambda: projection_selection(kernel, data)
        call.provenance = lambda: extract_intent_provenance(kernel, None, env, target)
        # Preserve output-only dimensions when reconstructing the executed signature.
        call.permissions = lambda: extract_intent_permissions(
            kernel, None, data, target, outputs=explicit_outputs() if explicit_outputs else None
        )
        return call
    args = data
    if target == "bangc":
        from ..harness import transfer_to_device

        args = tuple(transfer_to_device(x, env.device) if hasattr(x, "shape") else x for x in data)
    if spec.symbol == "embedding":
        args = (data[0], data[1].reshape(-1))
    if spec.symbol == "roll_forward":
        args = (data[0].reshape(-1), data[0].shape[1])
    call = bind_definition(definition, target, args, env, env.device, author_program=symbol)
    if spec.symbol == "attention_sink_decode":
        heads = call.result
        call.result = lambda: heads().reshape(len(args[0]), 1, -1)
    if spec.symbol == "rope":
        call.result = lambda: args[:2]
    if spec.symbol == "qkv_projection":
        packed_result = call.result
        call.result = lambda: packed_result().unbind(0)
    if spec.symbol == "roll_forward":
        original = call.result
        call.result = lambda: original().view_as(data[0])
    if spec.symbol == "embedding":
        original = call.result
        call.result = lambda: original().view(*data[1].shape, data[0].shape[1])
    return call


def preallocated(symbol, data):
    x = data[0]
    if symbol == "geglu_tanh":
        return x.new_empty((x.size(0), x.size(1)//2))
    return x.new_empty((len(data[2])-1, x.size(1), data[1].size(1)))


def reference(source, name, spec, case, data, env):
    if name in GPU_EXTRA.get(source, {}) or (
            source == "cutile" and name in ("batched_gemm", "dense_gemm", "tilegym_dense_gemm")):
        from ..references.cuda_corpus import prepare
        return prepare(source, name, data, env)
    if source == "bangc" and spec.symbol == "paged_decode":
        from ..implementations.tmo import prepare
        return prepare(data, env)
    if source == "bangc":
        from ..implementations.cnnl_operators import prepare
        return prepare(spec.symbol, data, env)
    if source == "mojo":
        from ..references import pytorch_cpu

        fn = getattr(pytorch_cpu, spec.eager)
        if spec.symbol == "block_sparse_gqa_decode":
            fn = partial(fn, block_size=32)
        if spec.symbol == "paged_decode":
            fn = partial(fn, page_size=data[1].size(1))
        if spec.symbol == "gemma_decode":
            fn = partial(fn, window_size=data[4], soft_cap=data[5], kv_len_per_split=256)
            data = data[:4]
        if spec.symbol in ("gemma_gqa_prefill", "sliding_window_attention"):
            data = data[:4]
        if spec.symbol in ("grouped_weight_gradient", "geglu_tanh"):
            out = preallocated(spec.symbol, data)
            call = eager_launch(fn, (*data, out))
            call.result = lambda: out
            call.metadata.update(timing_boundary="host_entry_preallocated")
        elif spec.symbol == "attention_sink_decode":
            call = eager_launch(lambda *args: fn(*args).reshape(len(args[0]), 1, -1), data)
        else:
            call = eager_launch(fn, data)
        call.metadata.update(library="PyTorch CPU", reference_source="references/pytorch_cpu.py",
                             reference_function=spec.eager)
        if spec.symbol in ("gemma_decode", "paged_decode", "block_sparse_gqa_decode"):
            call.metadata.update(timing_boundary="host_entry_split_workspace",
                                 allocation_policy="eager_temporaries_and_output")
        return call
    if source == "cutile" and spec.symbol != "relu":
        from ..source_support import tilegym_source, official_source, functional_launch

        if spec.symbol == "swiglu":
            module = tilegym_source(None, "references/tilegym/activation/swiglu/swiglu.py",
                                    "swiglu", needs_utils=True)
            launch = lambda: module.swiglu(*data)
        elif spec.symbol == "softmax":
            module = tilegym_source(None, "references/tilegym/normalization/softmax/softmax.py",
                                    "chunked_softmax")
            launch = lambda: module.softmax(data[0], use_tma=False, use_chunked=True)
        elif spec.symbol == "layer_norm":
            module = official_source(None, "references/cutile-python/normalization/layer_norm/LayerNorm_runtime.py",
                                     "layer_norm")
            launch = lambda: module.cutile_layer_norm(*data[:3], data[4])
        else:
            raise ValueError(spec)
        call = functional_launch(launch)
        call.device = env.device
        call.metadata.update(library=module.__name__)
        return call
    from .programs import prepare_program_reference
    return prepare_program_reference(spec.symbol, {"arguments": data}, env, BASELINES[source])


def interval_pair(name):
    """Size both authors identically so even the whole-row program is measurable."""
    author, shape = INTERVAL_AUTHORS[name]
    spec = replace(OPERATORS["mojo"][name], shape=shape)
    participants = {
        label: Implementation(label, partial(generated, replace(spec, author=symbol), "mojo"))
        for label, symbol in zip(INTERVAL_ARMS, (name, author), strict=True)
    }
    return Workload(
        "decomposition/" + name, [Case("short_intervals", {"shape": shape})],
        partial(inputs, "mojo", spec), participants, family="decomposition",
        default_baseline=INTERVAL_ARMS[0], oracle=partial(oracle, spec),
        tolerance=ToleranceOverride(atol=spec.atol, rtol=spec.rtol, allow_same_fallback=False,
                                    reason="Both authors use the same submitted FP16 bounds"),
    )


def build(key):
    source, name = key.split("/")
    spec = OPERATORS[source][name]
    case, exits = coordinates(source, name)
    implementations = {f"intent:{t}": Implementation(f"intent:{t}", partial(generated, spec, t))
                       for t in exits}
    baseline = comparator(source, name)
    if baseline:
        implementations[baseline] = Implementation(baseline, partial(reference, source, name, spec))
    return Workload(
        task_name(source, name), [Case(case)], partial(inputs, source, spec), implementations,
        family="operators", default_baseline=baseline, oracle=partial(oracle, spec),
        fp64_oracle=partial(oracle, spec, ideal=True) if spec.symbol == "paged_decode" else None,
        # Both submitted writers publish BF16 split vectors and BF16 results
        # from FP16 queries. Round the independent FP64 oracle once per result.
        output_dtypes=({label: "bfloat16" for label in implementations}
                       if (source, name) == ("triton", "splitk_paged_attention") else {}),
        tolerance=ToleranceOverride(atol=spec.atol, rtol=spec.rtol, allow_same_fallback=False,
                                    reason="Fixed per-operator numerical bounds for the registered comparison"),
    )


def grouped_pair(key):
    """Compare two author decompositions against the same external source."""
    from dataclasses import replace

    source, _, name = key.rpartition("/")
    source = source or "cutile"
    base = build(source + "/" + name)
    spec = OPERATORS[source][name]
    _, exits = coordinates(source, name)
    baseline = comparator(source, name)
    participants = {baseline: base.implementations[baseline]}
    formats = {baseline: base.output_dtypes[baseline]} if baseline in base.output_dtypes else {}
    for target in exits:
        for label in forward_authors(name, target, source):
            symbol = label.partition("@")[2]
            participants[label] = Implementation(label, partial(generated, replace(spec, author=symbol), target))
            if symbol in PAGED_BF16:
                formats[label] = "bfloat16"
    return replace(base, name="decomposition/" + key, family="decomposition",
                   implementations=participants, output_dtypes=formats)

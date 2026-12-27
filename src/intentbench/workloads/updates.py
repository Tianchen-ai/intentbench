"""Whole state-changing calls with separate initial storage for each participant."""

from dataclasses import dataclass, replace
from functools import partial

from ..model import Case, Implementation, Workload
from .host import limits
from .submitted import Operator, coordinates, eager_launch, generated


@dataclass(frozen=True)
class Update:
    author: str
    reference: str
    state: tuple
    bounds: tuple
    dtype: str = "float32"


_ADAM = Update("adamw", "adamw", (1, 2, 3), ((1e-5, 1e-5),) * 3)
_INDEX = Update("scaled_index_add_unique", "scaled_index_add", (0,), (0.02, 0.01), "float16")
_BALANCE = Update("balance_logits", "mhc_sinkhorn", (0,), (0.0002, 0.0001))
_PROJECT = Update(
    "split_projection_rms", "mhc_gemm_rms_scale", (), ((0.05, 0.02), (0.005, 0.001)), "bfloat16"
)
_CONV = Update("varlen_causal_conv1d", "varlen_causal_conv1d", (), ((0.05, 0.05), (0.0, 0.0)), "bfloat16")
_BACKWARD = Update(
    "flash_attention_backward",
    "prepare_attention_backward",
    (),
    ((0.125, 0.0), (0.25, 0.0), (0.125, 0.0)),
    "float16",
)
_SPARSE = Update(
    "token_sparse_mla_value_prefill", "token_sparse_mla_value_prefill", (), (0.1, 0.05), "bfloat16"
)
_LOGITS = Update("fp8_mqa_logits", "fp8_mqa_logits", (), (0.02, 0.02), "float8_e4m3fn")
_GROUP_BOUNDS = ((16.0, 0.125), (1.0e-6, 1.0e-4))
_GROUP = Update("groupwise_e4m3", "fp8_groupwise_quantize", (1,), _GROUP_BOUNDS, "bfloat16")
_SPLIT = Update("scaled_fp8_splitk_matmul", "scaled_fp8_splitk_matmul", (2,), (0.5, 0.01), "float8_e4m3fn")
STUDIES = {
    ("mojo", "unique_consecutive"): Update(
        "unique_consecutive", "unique_consecutive", (1,), ((0.0, 0.0),) * 4, "int32"
    ),
    ("mojo", "adamw_split"): Update("adamw_split", "adamw", (1, 2, 3), ((2.0e-6, 0.0),) * 3),
    ("mojo", "adafactor"): Update(
        "adafactor", "adafactor", (1, 2, 3, 4), ((2.0e-5, 0.0),) + ((2.0e-7, 0.0),) * 3
    ),
    ("mojo", "adafactor_scalar_product"): Update(
        "adafactor_scalar_product", "adafactor", (1, 2, 3, 4), ((2.0e-6, 0.0),) + ((2.0e-7, 0.0),) * 3
    ),
    ("mojo", "group_norm_silu_backward"): Update(
        "group_norm_silu_backward",
        "group_norm_silu_backward",
        (6, 7),
        ((0.04, 0.0), (0.03, 0.0), (0.03, 0.0)),
        "bfloat16",
    ),
    ("mojo", "moe_expert_ffn"): Update("moe_expert_ffn", "moe_expert_ffn", (7,), (0.002, 0.0), "float16"),
    ("mojo", "fp8_groupwise_quantize"): _GROUP,
    ("mojo", "nvfp4_quantize"): Update(
        "nvfp4_quantize", "nvfp4_quantize", (2, 3), ((0.0, 0.0),) * 2, "bfloat16"
    ),
    ("triton", "fp8_groupwise_quantize"): _GROUP,
    ("mojo", "per_token_fp8"): Update("groupwise_e4m3", "f32_groupwise_fp8_quantize", (1,), _GROUP_BOUNDS),
    ("mojo", "scaled_fp8_splitk_gemm"): _SPLIT,
    # The original CUDA task distributes the splits. A target may still
    # choose private output ownership for a dead relaxed atomic update.
    ("triton", "scaled_fp8_splitk_gemm"): replace(_SPLIT, author="scaled_fp8_splitk_atomic"),
    **{
        (source, "padded_rope_cache_update"): Update(
            "padded_rope_cache_update",
            "padded_rope_cache_update",
            (),
            ((0.002, 0.002), (0.002, 0.002), (0.0, 0.0)),
            "float16",
        )
        for source in ("mojo", "triton")
    },
    ("mojo", "reshape_and_cache"): Update(
        "paired_cache_updates", "reshape_and_cache", (3, 4), ((0.0, 0.0),) * 2, "float16"
    ),
    ("mojo", "reshape_and_cache_split"): Update(
        "separate_cache_updates", "reshape_and_cache", (3, 4), ((0.0, 0.0),) * 2, "float16"
    ),
    ("mojo", "partitioned_two_pass_max"): Update("partitioned_maximum", "partitioned_max", (), (0.0, 0.0)),
    ("mojo", "flaggems_fp8_mqa_logits"): _LOGITS,
    ("triton", "flaggems_fp8_mqa_logits"): _LOGITS,
    ("mojo", "token_sparse_mla_value_prefill"): _SPARSE,
    ("cutile", "sparse_mla_prefill"): _SPARSE,
    ("mojo", "token_sparse_mla_prefill"): Update(
        "token_sparse_mla_prefill",
        "token_sparse_mla_prefill",
        (),
        ((0.05, 0.0), (0.005, 0.0), (0.005, 0.0)),
        "bfloat16",
    ),
    ("mojo", "attention_backward"): _BACKWARD,
    ("mojo", "sparse_mla_backward"): Update(
        "sparse_mla_backward", "prepare_sparse_mla_backward", (), ((0.25, 0.05),) * 2, "bfloat16"
    ),
    ("cutile", "attention_backward"): _BACKWARD,
    ("mojo", "mhc_sinkhorn"): _BALANCE,
    ("cutile", "mhc_sinkhorn"): _BALANCE,
    ("mojo", "mhc_gemm_rms_scale"): _PROJECT,
    ("cutile", "mhc_gemm_rms_scale"): _PROJECT,
    ("mojo", "mhc_post"): Update("mix_residual", "mhc_apply_residual", (), (0.05, 0.02), "bfloat16"),
    ("cutile", "mhc_apply_residual"): Update(
        "mix_residual", "mhc_apply_residual", (), (0.1, 0.05), "bfloat16"
    ),
    ("mojo", "varlen_causal_conv1d"): _CONV,
    ("triton", "varlen_causal_conv1d"): _CONV,
    ("mojo", "rope_qk"): Update("rope", "rope_qk", (0, 1), ((0.002, 0.002),) * 2, "float16"),
    ("mojo", "rope_qk_partial"): Update(
        "rope_prefix", "rope_qk_partial", (0, 1), ((0.002, 0.002),) * 2, "float16"
    ),
    ("mojo", "rope_qk_bf16_inplace"): Update(
        "rope_prefix", "rope_qk_bf16", (0, 1), ((0.02, 0.01),) * 2, "bfloat16"
    ),
    ("mojo", "flaggems_fused_adamw"): _ADAM,
    ("triton", "flaggems_fused_adamw"): _ADAM,
    ("mojo", "scaled_index_add"): _INDEX,
    ("triton", "scaled_index_add"): _INDEX,
    ("mojo", "atomic_compare_exchange"): Update(
        "claim_zero_slots", "claim_zero_slots", (0,), ((0.0, 0.0),) * 2, "int32"
    ),
    ("mojo", "embedding_backward_atomic"): Update(
        "embedding_backward_atomic", "embedding_backward_atomic", (2,), (2e-6, 0.0)
    ),
    ("mojo", "moe_count_routes_product_domain"): Update(
        "count_route_pairs", "moe_count_routes", (1,), (0.0, 0.0), "int32"
    ),
    ("mojo", "flaggems_triangular_solve"): Update(
        "lower_triangular_solve", "triangular_solve", (1,), (1e-4, 1e-4)
    ),
    ("mojo", "cholesky"): Update("cholesky", "cholesky", (0,), (2e-4, 0.0)),
    ("mojo", "batched_cholesky_right_looking"): Update(
        "cholesky_right_looking", "cholesky", (0,), (3e-4, 0.0)
    ),
    ("mojo", "householder_qr"): Update("householder_qr", "householder_qr", (0,), ((3e-4, 0.0),) * 2),
}


def path(source, name):
    return f"updates/{source}/{name}"


SPARSE_PAIR = "decomposition/sparse_mla_prefill"
SPARSE_AUTHORS = (_SPARSE.author, "indexed_latent_fold")
SPARSE_LABELS = tuple("intent:cutile@" + program for program in SPARSE_AUTHORS)


def sparse_pair(key):
    """Both programs use the historical table, including holes and repeated ids."""
    base = build(key)
    participants = {"cutile": base.implementations["cutile"]}
    for label, author in zip(SPARSE_LABELS, SPARSE_AUTHORS, strict=True):
        spec = Operator(author, _SPARSE.dtype, (), 0.0)
        participants[label] = Implementation(label, partial(generated, spec, "cutile"))
    return replace(base, name=SPARSE_PAIR, family="decomposition", implementations=participants)


def register(suite):
    from .semantics import declare

    declare(SPARSE_PAIR, _SPARSE.dtype, dtypes=())
    suite.register(name=SPARSE_PAIR, family="decomposition", argument="cutile/sparse_mla_prefill",
                   factory="intentbench.workloads.updates:sparse_pair",
                   implementations=(*SPARSE_LABELS, "cutile"), default_baseline="cutile",
                   oracle="intentbench.workloads.updates:oracle")

    for (source, name), spec in STUDIES.items():
        key = path(source, name)
        declare(key, spec.dtype, dtypes=())
        _, targets = coordinates(source, name)
        baseline = "torch" if source == "mojo" else source
        suite.register(
            name=key,
            family="updates",
            argument=source + "/" + name,
            factory="intentbench.workloads.updates:build",
            implementations=tuple(f"intent:{t}" for t in targets) + (baseline,),
            default_baseline=baseline,
            oracle="intentbench.workloads.updates:oracle",
        )


def inputs(op, device, case, seed, *, dtype=None):
    import torch

    torch.manual_seed(seed)

    def bf(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16)

    if op == "sparse_mla_backward":
        from ..references.pytorch_cpu import prepare_sparse_mla_backward

        q, kv, dy = bf(1, 4096, 64, 576), bf(1, 8192, 1, 576), bf(1, 4096, 64, 512)
        pos = torch.arange(4096, dtype=torch.int32)[:, None]
        offsets = torch.arange(2048, dtype=torch.int32)
        ids = torch.where(offsets < pos, pos - offsets - 1, kv.size(1)).view(1, 4096, 1, 2048)
        scale = 576**-0.5
        out, logs, _ = prepare_sparse_mla_backward(q, kv, dy, ids, scale)
        return q, kv, dy, ids, out, logs, scale
    if op == "nvfp4_quantize":
        return (
            bf(8192, 4096),
            torch.ones(1),
            torch.empty(8192, 2048, dtype=torch.uint8),
            torch.empty(64, 64, 32, 4, 4, dtype=torch.uint8),
        )
    if op in ("adafactor", "adafactor_scalar_product"):
        grad = torch.randn(4096, 4096) * 0.01
        return (
            grad,
            torch.randn_like(grad),
            torch.rand(4096) * 0.01,
            torch.rand(4096) * 0.01,
            torch.zeros(1),
            0.8,
            0.01,
            1.0e-8,
        )
    if op == "group_norm_silu_backward":
        x = bf(32, 256, 1024)
        dy, w, bias = torch.randn_like(x), torch.randn(256), torch.randn(256)
        z = x.float().view(32, 32, -1)
        return (
            x,
            dy,
            w,
            bias,
            z.mean(-1),
            (z.var(-1, unbiased=False) + 1e-5).rsqrt(),
            torch.zeros_like(w),
            torch.zeros_like(bias),
            1.0 / 8192,
        )
    if op == "moe_expert_ffn":
        tokens = torch.arange(4096, dtype=torch.int32).repeat_interleave(2)
        weights = torch.full((8192,), 0.5)
        experts = torch.arange(8192) % 8
        members = experts.argsort(stable=True).int()
        offsets = torch.arange(0, 8193, 1024, dtype=torch.int32)
        x = torch.randn(4096, 4096, dtype=torch.float16) / 64.0
        up = torch.randn(8, 4096, 14336, dtype=torch.float16) / 64.0
        down = torch.randn(8, 14336, 4096, dtype=torch.float16) / (14336**0.5)
        return x, offsets, members, tokens, weights, up, down, torch.zeros_like(x, dtype=torch.float32)
    if op == "unique_consecutive":
        v = (torch.randint(0, 5, (64, 4096), dtype=torch.int32) == 0).cumsum(1, dtype=torch.int32)
        return v, torch.zeros_like(v)
    if op == "groupwise_e4m3":
        width = 4096 if dtype == "bfloat16" else 8192
        x = torch.randn(8192, width, dtype=getattr(torch, dtype), device=device)
        return x, torch.zeros(8192, width // 128, device=device), 1.0e-12 if width == 4096 else 1.0e-4
    if op in ("scaled_fp8_splitk_matmul", "scaled_fp8_splitk_atomic"):
        a = bf(4096, 4096).to(torch.float8_e4m3fn).view(4096, 4, 4, 256)
        b = bf(4096, 14336).to(torch.float8_e4m3fn).view(4, 4, 256, 14336)
        return a, b, torch.zeros(4096, 14336, dtype=torch.float16, device=device), 1.0, 1.0
    if op == "partitioned_maximum":
        return (-torch.rand(128, 257),)
    if op in ("separate_cache_updates", "paired_cache_updates"):
        k = torch.randn(4096, 8, 128, dtype=torch.float16)
        v = torch.randn_like(k)
        slots = torch.randperm(2048 * 16)[:4096].int()
        keys = torch.zeros(2048, 16, 8, 128, dtype=k.dtype)
        return k, v, slots, keys, torch.zeros_like(keys)
    if op == "padded_rope_cache_update":

        def heads(n):
            return torch.randn(32, n, 128, device=device, dtype=torch.float16)

        packed = heads(48) if device == "cpu" else torch.cat((heads(32), heads(8), heads(8)), 1)
        return packed, torch.full((32,), 8193, device=device, dtype=torch.int32), 10000.0, 1.0
    if op == "fp8_mqa_logits":

        def quantized(*shape):
            return (torch.randn(*shape, device=device, dtype=torch.float16) * 0.25).to(torch.float8_e4m3fn)

        q, kv = quantized(256, 32, 128), quantized(4096, 128)
        scale = 0.5 + torch.rand(4096, device=device)
        mix = torch.rand(256, 32, device=device) * 0.1
        rows = torch.arange(256, dtype=torch.int32, device=device)
        return q, kv, scale, mix, rows % 17, 4096 - rows % 19
    if op == "token_sparse_mla_prefill":
        q, qr = bf(64, 8, 512) * 0.1, bf(64, 8, 64) * 0.1
        k, kr = bf(4096, 512) * 0.1, bf(4096, 64) * 0.1
        selected = torch.randint(0, 4096, (64, 256), dtype=torch.int32)
        selected[:, -2], selected[:, -1] = -1, 4096
        return q, qr, k, kr, selected, 576**-0.5
    if op == "token_sparse_mla_value_prefill":
        q = bf(64, 2048, 128).transpose(0, 1).contiguous()
        if device == "cuda":
            k, v = bf(4096, 128), bf(4096, 128)
            qr = bf(64, 2048, 64).transpose(0, 1).contiguous()
        else:
            qr = bf(64, 2048, 64).transpose(0, 1).contiguous()
            k, v = bf(4096, 128), bf(4096, 128)
        kr = bf(4096, 64)
        selected = (
            torch.arange(2048, dtype=torch.int32, device=device)[:, None]
            - torch.arange(512, dtype=torch.int32, device=device)
        ).clamp_min_(0)
        return q, qr, k, v, kr, selected, 192**-0.5
    if op == "flash_attention_backward":

        def half(heads):
            return torch.randn(2, heads, 1024, 64, dtype=torch.float16, device=device) * 0.5

        q, k, v = half(8), half(2), half(2)
        dy = torch.randn_like(q) * 0.05
        from ..references.pytorch_cpu import causal_attention_with_log2_lse

        y, log2 = causal_attention_with_log2_lse(q.float(), k.float(), v.float(), 0.125)
        return q, k, v, y.half(), dy, log2, 0.125
    if op == "balance_logits":
        return (torch.randn(8192, 4, 4, device=device),)
    if op == "split_projection_rms":
        return bf(2048, 16384), bf(16384, 24), bf(24)
    if op == "mix_residual":
        if device == "cpu":
            layer = bf(4096, 2560)
            return bf(4096, 4, 2560), layer, torch.randn(4096, 4), torch.randn(4096, 4, 4)
        return bf(2048, 4, 4096), bf(2048, 4096), bf(2048, 4).float(), bf(2048, 4, 4).float()
    if op == "varlen_causal_conv1d":
        lengths = (2048, 1536, 1024, 512)
        offsets = torch.tensor([0, 2048, 3584, 4608, 5120], dtype=torch.int64, device=device)
        chunks = torch.tensor(
            [(i, p) for i, n in enumerate(lengths) for p in range((n + 63) // 64)],
            dtype=torch.int32,
            device=device,
        )
        return (
            bf(sum(lengths), 4096),
            offsets,
            chunks,
            torch.randn(4096, 4, device=device),
            torch.randn(4096, device=device),
        )
    if op in ("rope", "rope_prefix"):
        bf = dtype == "bfloat16"
        partial = op == "rope_prefix" and not bf
        batch, length = (2 if bf else 4), (2048 if partial else 4096)

        def view(h):
            x = torch.randn(batch, h, length, 128, dtype=getattr(torch, dtype))
            return x * 0.1 if partial else x

        q, k = view(32), view(8)
        if bf:
            c = torch.randn(1, length, 128, dtype=torch.bfloat16)
            return q, k, c, torch.randn_like(c)
        if partial:
            angles = torch.randn(1, length, 32)
        else:
            freq = 1.0 / (10000 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
            angles = torch.outer(torch.arange(length, dtype=torch.float32), freq).unsqueeze(0)
        doubled = angles.repeat(1, 1, 2)
        return q, k, doubled.cos().half(), doubled.sin().half()
    if op == "adamw_split":
        g = torch.randn(8388608) * 0.01
        return (
            g,
            torch.randn_like(g),
            torch.randn_like(g) * 0.01,
            torch.rand_like(g) * 0.01,
            0.001,
            0.9,
            0.999,
            10.0,
            1000.0,
            1.0e-8,
            0.01,
        )
    if op == "adamw":
        g = torch.randn(8388608, device=device)
        return (
            g,
            torch.randn_like(g),
            torch.randn_like(g),
            torch.rand_like(g) + 0.5,
            0.001,
            0.9,
            0.999,
            1 - 0.9**10,
            1 - 0.999**10,
            1e-8,
            0.01,
        )
    if op == "scaled_index_add_unique":

        def half(*shape):
            return torch.randn(shape, device=device, dtype=torch.float16)

        initial, rows = half(65536, 1, 4096), half(32768, 1, 4096)
        return initial, torch.arange(0, 65536, 2, device=device), rows, half(4096), 1.0
    if op == "claim_zero_slots":
        return ((torch.arange(65536, dtype=torch.int32) % 3 != 0).int() * 2,)
    if op == "embedding_backward_atomic":
        return (
            torch.arange(32768, dtype=torch.int32) * 17 % 8192,
            torch.randn(32768, 1021) * 0.001,
            torch.zeros(8192, 1021),
        )
    if op == "count_route_pairs":
        return torch.randint(0, 64, (4096, 2), dtype=torch.int32), torch.zeros(64, dtype=torch.int32)
    if op == "lower_triangular_solve":
        lower = torch.randn(4096, 16, 16).tril()
        lower.diagonal(dim1=-2, dim2=-1).add_(2.0)
        return lower, torch.randn(4096, 16)
    if op in ("cholesky", "cholesky_right_looking"):
        a = torch.randn(256, 16, 16)
        return (a @ a.mT + 16 * torch.eye(16),)
    if op == "householder_qr":
        return (torch.randn(128, 32, 16),)
    raise KeyError(op)


def oracle(op, case, data):
    import torch

    if op == "sparse_mla_backward":
        from ..references.latent import gradient

        return gradient(*data)
    if op == "nvfp4_quantize":
        x, scale, _, buf = data
        grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        packed, scales = [], []
        for rows in x.split(128):
            values = rows.float().view(128, -1, 16)
            factor = (values.abs().amax(-1) / 6 * scale).clamp_min(2.0**-16).to(torch.float8_e4m3fn)
            z = values * (scale / factor.float())[..., None]
            distance = (z.abs()[..., None] - grid).abs()
            low, high = distance.argmin(-1), 7 - distance.flip(-1).argmin(-1)
            codes = torch.where(low % 2 == 0, low, high) | (z.signbit().int() << 3)
            codes = codes.view(128, -1, 2)
            packed.append((codes[..., 0] + 16 * codes[..., 1]).byte())
            scales.append(factor.view(torch.uint8).view(4, 32, -1, 4).permute(2, 1, 0, 3))
        return torch.cat(packed), torch.stack(scales).reshape_as(buf).flatten()
    if op in ("adafactor", "adafactor_scalar_product"):
        g, p, rows, cols, mean, decay, lr, eps = data
        squares = g.double().square()
        r = rows.double().lerp(squares.mean(1), 1.0 - decay)
        c = cols.double().lerp(squares.mean(0), 1.0 - decay)
        avg = mean.double() + r.mean()
        updated = p.double() - lr * g.double() / (torch.outer(r, c) / avg.clamp_min(eps) + eps).sqrt()
        return updated.float(), r.float(), c.float(), avg.float()
    if op == "moe_expert_ffn":
        x, offsets, members, tokens, weights, up, down, out = data
        result = out.clone()
        for i in range(len(up)):
            ids = members[offsets[i] : offsets[i + 1]].long()
            rows = tokens[ids].long()
            h = (x[rows].float() @ up[i].float()).relu().half()
            result.index_add_(0, rows, (h.float() @ down[i].float()) * weights[ids, None])
        return result
    if op == "group_norm_silu_backward":
        x, dy, w, b, mean, inv, dw, db, inv_count = data
        z = ((x.float().view(*mean.shape, -1) - mean[..., None]) * inv[..., None]).reshape_as(x)
        v = z * w[None, :, None] + b[None, :, None]
        s = v.sigmoid()
        g = dy.float() * s * (1.0 + v * (1.0 - s))
        adj = (g * w[None, :, None]).view(*mean.shape, -1)
        norm = z.view_as(adj)
        dx = (adj - adj.mean(-1, True) - norm * (norm * adj).mean(-1, True)) * inv[..., None]
        return dx.view_as(x).bfloat16(), dw + (g * z).sum((0, 2)), db + g.sum((0, 2))
    if op == "unique_consecutive":
        x, base = data
        values, inverse = torch.zeros_like(x), torch.zeros_like(x)
        lengths = base.clone()
        sizes = x.new_empty(len(x))
        for i, row in enumerate(x):
            v, idx, count = torch.unique_consecutive(row, return_inverse=True, return_counts=True)
            sizes[i] = v.numel()
            values[i, : v.numel()] = v
            inverse[i] = idx
            lengths[i, : v.numel()] += count.int()
        return values, inverse, sizes, lengths
    if op == "groupwise_e4m3":
        x, _, lower = data
        block = x.double().unflatten(1, (-1, 128))
        peak = torch.linalg.vector_norm(block, ord=float("inf"), dim=2)
        scale = peak.clamp_min(lower) / 448.0
        encoded = (block / scale[..., None]).clamp(-448.0, 448.0).float().to(torch.float8_e4m3fn)
        return encoded.flatten(1), scale.float()
    if op in ("scaled_fp8_splitk_matmul", "scaled_fp8_splitk_atomic"):
        a, b, base, sa, sb = data
        result = base.clone()
        # Keep the FP16 rounding and addition at the boundary of each split.
        # Full FP32 products are exact for this pair of E4M3 inputs.
        for left, right in zip(a.float().unbind(2), b.float().unbind(1), strict=True):
            value = torch.tensordot(left, right, dims=([1, 2], [0, 1]))
            result.add_((value * sa * sb).half())
        return result
    if op == "partitioned_maximum":
        return data[0].sort(-1).values[:, -1]
    if op in ("separate_cache_updates", "paired_cache_updates"):
        k, v, slots, keys, values = data

        def scatter(x, cache):
            return cache.flatten(0, 1).index_copy(0, slots.long(), x).view_as(cache)

        return scatter(k, keys), scatter(v, values)
    if op == "padded_rope_cache_update":
        packed, lengths, theta, scale = data
        half = packed.size(-1) // 2
        powers = torch.arange(half, device=packed.device).float() / -half
        angle = ((lengths - 1).float()[:, None] * (theta**powers)[None]) / scale
        x, y = packed[:, :40].float().chunk(2, -1)
        z = torch.complex(x, y) * torch.exp(1j * angle[:, None])
        rotated = torch.cat((z.real, z.imag), -1).half()
        return rotated[:, :32], rotated[:, 32:], packed[:, 40:].clone()
    if op == "fp8_mqa_logits":
        q, kv, scale, mix, lo, hi = data
        scores = torch.einsum("qhd,kd->qhk", q.double(), kv.double()).clamp_min(0)
        logits = torch.einsum("qhk,qh,k->qk", scores, mix.double(), scale.double())
        keys = torch.arange(len(kv), device=q.device)
        return logits.masked_fill((keys < lo[:, None]) | (keys >= hi[:, None]), -torch.inf).float()
    if op in ("token_sparse_mla_prefill", "token_sparse_mla_value_prefill"):
        import math

        stats = op == "token_sparse_mla_prefill"
        q, qr, k = data[:3]
        v = k if stats else data[3]
        kr, ids, scale = data[-3:]
        keys = torch.cat((k, kr), -1).float()
        values, peaks, logs = [], [], []
        for start in range(0, len(q), 16):
            section = slice(start, start + 16)
            positions = ids[section].long()
            safe = positions.clamp(0, len(k) - 1)
            queries = torch.cat((q[section], qr[section]), -1).float()
            scores = (queries @ keys[safe].mT) * scale
            scores.masked_fill_(((positions < 0) | (positions >= len(k)))[:, None], -torch.inf)
            if stats:
                logs.append(scores.logsumexp(-1) / math.log(2))
                peaks.append(scores.amax(-1).nan_to_num(neginf=0.0) / math.log(2))
            values.append((scores.softmax(-1).nan_to_num() @ v[safe].float()).to(q.dtype))
        out = torch.cat(values)
        return (out, torch.cat(peaks), torch.cat(logs)) if stats else out
    if op == "flash_attention_backward":
        q, k, v, _, dy, _, scale = data
        b, h, n, d = q.shape
        group = h // k.size(1)
        qh = q.double().reshape(b, k.size(1), group, n, d)
        gradient = dy.double().reshape_as(qh)
        scores = (qh @ k.double()[:, :, None].mT) * scale
        mask = torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1)
        p = scores.masked_fill(mask, -torch.inf).softmax(-1)
        dp = gradient @ v.double()[:, :, None].mT
        ds = p * (dp - (p * dp).sum(-1, keepdim=True)) * scale
        dq = (ds @ k.double()[:, :, None]).reshape_as(q)
        dk = (ds.mT @ qh).sum(2)
        dv = (p.mT @ gradient).sum(2)
        return dq.half(), dk.half(), dv.half()
    if op == "balance_logits":
        log_mass = data[0].double()
        for _ in range(20):
            for axis in (-1, -2):
                log_mass = log_mass - log_mass.logsumexp(axis, keepdim=True)
        return log_mass.exp().float()
    if op == "split_projection_rms":
        x, w, b = data
        rms = x.double().square().mean(-1, keepdim=True).sqrt()
        z = (x.double() @ w.double()) / rms + b.double()
        z[:, :4] = z[:, :4].sigmoid()
        z[:, 4:8] = 2 * z[:, 4:8].sigmoid()
        return z.bfloat16(), rms.float()
    if op == "mix_residual":
        r, layer, post, mix = data
        residual = torch.einsum("tij,tjd->tid", mix.double(), r.double())
        return (residual + post.double()[..., None] * layer.double()[:, None]).to(r.dtype)
    if op == "varlen_causal_conv1d":
        from torch.nn import functional as F

        x, offsets, _, w, bias = data
        width = w.size(1)
        states, outputs = [], []
        for seq in x.split(offsets.diff().tolist()):
            p = F.pad(seq.double().T, (width - 1, 0))
            y = F.conv1d(p, w.double()[:, None], bias.double(), groups=x.size(1))
            outputs.append(F.silu(y.T).to(x.dtype))
            states.append(p.T[-width:].to(x.dtype))
        return torch.cat(outputs), torch.stack(states)
    if op in ("rope", "rope_prefix"):
        q, k, c, s = data
        half = c.size(-1) // 2

        def rotate(x):
            angle = torch.complex(c[..., :half].float(), s[..., :half].float())
            values = torch.complex(x[..., :half].float(), x[..., half : 2 * half].float())
            z = angle * values
            return torch.cat((z.real.to(x.dtype), z.imag.to(x.dtype), x[..., 2 * half :]), -1)

        return rotate(q), rotate(k)
    if op in ("adamw", "adamw_split"):
        g, p, m, v, lr, b1, b2, c1, c2, eps, decay = data
        if op == "adamw_split":
            c1, c2 = 1.0 / c1, 1.0 / c2
        first = m.double().lerp(g.double(), 1 - b1)
        second = v.double().lerp(g.double().square(), 1 - b2)
        update = first / c1 / ((second / c2).sqrt() + eps)
        return (p.double() * (1 - lr * decay) - lr * update).float(), first.float(), second.float()
    if op == "scaled_index_add_unique":
        base, ids, src, scale, alpha = data
        return base.float().index_add(0, ids, src.float() * scale.float(), alpha=alpha).half()
    if op == "claim_zero_slots":
        (state,) = data
        return state.masked_fill(state == 0, 1), state.clone()
    if op == "embedding_backward_atomic":
        ids, grad, base = data
        return base.double().scatter_add(0, ids.long()[:, None].expand_as(grad), grad.double()).float()
    if op == "count_route_pairs":
        ids, counts = data
        return counts.scatter_add(0, ids.flatten().long(), torch.ones_like(ids.flatten()))
    if op == "lower_triangular_solve":
        lower, x = data
        return (
            torch.linalg.solve_triangular(lower.double(), x.double()[..., None], upper=False)
            .squeeze(-1)
            .float()
        )
    if op in ("cholesky", "cholesky_right_looking"):
        return torch.linalg.cholesky_ex(data[0].double(), check_errors=True).L.float()
    if op == "householder_qr":
        # Compute compact Householder reflectors independently, including tau.
        a = data[0].double()
        tau = []
        for j in range(a.size(2)):
            v = a[:, j:, j].clone()
            alpha = v[:, 0].clone()
            nz = v[:, 1:].count_nonzero(dim=-1) != 0
            beta = -torch.copysign(v.norm(dim=-1), alpha)
            t = torch.where(nz, 1 - alpha / beta, 0)
            v[:, 1:] /= torch.where(nz, alpha - beta, 1)[:, None]
            v[:, 0] = 1.0
            tail = a[:, j:, j + 1 :]
            tail -= v[..., None] * ((v[:, None] @ tail) * t[:, None, None])
            a[:, j, j] = torch.where(nz, beta, alpha)
            a[:, j + 1 :, j] = v[:, 1:]
            tau.append(t)
        return a.float(), torch.stack(tau, 1).float()
    raise KeyError(op)


def prepare(source, name, spec, label, case, data, env):
    args = tuple(value.clone() if i in spec.state else value for i, value in enumerate(data))
    padded = spec.author == "padded_rope_cache_update" and label != "triton"
    if padded:
        packed, lengths, theta, scale = args
        b, _, d = packed.shape
        rows = b * 32
        cache = b * 8193 * 8
        storage = packed.new_empty((rows + 2 * cache, d))
        args = packed, lengths, storage, theta, scale
    if label.startswith("intent:"):
        if spec.author == "flash_attention_backward":
            from .attention import natural_lse

            args = natural_lse(*args)
        call = generated(Operator(spec.author, spec.dtype, (), 0.0), label.split(":")[1], case, args, env)
    elif label == "torch":
        from ..references import pytorch_cpu

        reference_args = args[:2] + args[3:] if spec.author == "varlen_causal_conv1d" else args
        if spec.author == "groupwise_e4m3":
            reference_args = args[:2]
        if spec.author == "adamw_split":
            reference_args = (*args[:7], 1.0 / args[7], 1.0 / args[8], *args[9:])
        if spec.author == "sparse_mla_backward":
            q, kv, dy, ids, _, _, scale = args
            _, _, backward = pytorch_cpu.prepare_sparse_mla_backward(q, kv, dy, ids, scale)
            call = eager_launch(backward, ())
        elif spec.author == "flash_attention_backward":
            q, k, v, _, dy, _, scale = args
            import torch

            with torch.inference_mode(False), torch.enable_grad():
                _, _, backward = pytorch_cpu.prepare_attention_backward(
                    q.clone(), k.clone(), v.clone(), dy.clone(), scale
                )
            call = eager_launch(backward, ())
        else:
            call = eager_launch(getattr(pytorch_cpu, spec.reference), reference_args)
        call.metadata.update(
            library="PyTorch CPU",
            reference_source="references/pytorch_cpu.py",
            reference_function=spec.reference,
        )
        if spec.reference == "adafactor":
            call.result = lambda: args[1:5]
        if spec.author == "unique_consecutive":
            raw = call.result
            call.result = lambda: (*raw(), args[1])
        if spec.author in ("flash_attention_backward", "sparse_mla_backward"):
            call.metadata.update(
                timing_boundary="host_entry_split_workspace",
                allocation_policy="eager_temporaries_and_output",
            )
    else:
        from ..references.cuda_corpus import prepare as upstream

        call = upstream(source, name, args, env)
    if padded:
        q = storage[:rows].view(b, 32, d)
        k = storage[rows : rows + cache].view(b, 8193, 8, d)
        v = storage[rows + cache :].view_as(k)
        call.result = lambda: (q, k[:, -1], v[:, -1])
        # These three slices are fully overwritten. The rest of the cache
        # is unobserved and never read by either participant.
        call.reset = None
    if spec.author == "nvfp4_quantize":
        call.result = lambda: (args[2], args[3].flatten())
        # Both buffers are completely overwritten. Allocation stays outside the clock.
        call.metadata.update(timing_boundary="host_entry_preallocated")
        return call
    if spec.author == "moe_expert_ffn":
        call.metadata.update(timing_boundary="host_entry_preallocated")
    if spec.state and call.reset is None:

        def restore():
            for slot in spec.state:
                args[slot].copy_(data[slot])

        call.reset = restore
    if spec.state:
        call.replayable = False
    return call


def build(key):
    source, name = key.split("/")
    spec = STUDIES[source, name]
    case, targets = coordinates(source, name)
    baseline = "torch" if source == "mojo" else source
    labels = [f"intent:{t}" for t in targets] + [baseline]
    arms = {k: Implementation(k, partial(prepare, source, name, spec, k)) for k in labels}
    return Workload(
        path(source, name),
        [Case(case)],
        partial(inputs, spec.author, "cpu" if source == "mojo" else "cuda", dtype=spec.dtype),
        arms,
        family="updates",
        default_baseline=baseline,
        oracle=partial(oracle, spec.author),
        tolerance=limits(spec.bounds),
    )

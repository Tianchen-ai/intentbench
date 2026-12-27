"""Independent definitions using direct tensor algebra and preserved rounding points."""
import torch
from torch.nn import functional as F


def evaluate(name, data, *, ideal=False):
    x, *args = data

    def wide(t):
        return t.double() if ideal else t.float()

    def emit(v):
        return v if ideal else v.to(x.dtype)

    if name == "quantized_gemm":
        w, bias, residual, scale = args
        product = torch.addmm(wide(bias), wide(x), wide(w))
        value = (product.clamp_min(0) + wide(residual)) / wide(scale)
        return value.trunc().clamp(-128, 127).to(torch.int8)
    if name == "weight_only_int4":
        packed, scale = args
        codes = torch.stack([(packed >> shift) & 15 for shift in range(0, 32, 4)], 1).flatten(0, 1)
        weight = torch.where(codes < 8, codes, codes - 16)
        return emit(wide(x) @ (weight * wide(scale).repeat_interleave(64, 0)))
    if name in ("w4a8_gemm", "bitnet_int2_decode"):
        packed, = args
        pos = torch.arange(x.size(1))
        if name == "bitnet_int2_decode":
            source = packed[:, 4 * (pos // 16) + pos % 4]
            w = (source.int() >> (2 * ((pos // 4) % 4))) & 3
            return (x.double() @ w.double().T).int()
        codes = (packed[:, pos // 2].int() >> (4 * (pos % 2))) & 15
        w = torch.where(codes < 8, codes, codes - 16)
        return (w.double() @ x.double().T).int()

    if name in ("max_pool2d", "flaggems_max_pool2d_with_indices"):
        # Enumerate only physical pixels. Padding cannot win a tie at -inf.
        # PyTorch returns the first maximum and the last NaN in scan order.
        h, w = x.shape[-2:]
        shape = (*x.shape[:-2], (h + 1) // 2, (w + 1) // 2)
        peak = x.new_full(shape, -torch.inf)
        pos = torch.full(shape, -1, dtype=torch.int64, device=x.device)
        grid = torch.arange(h * w, device=x.device).view(h, w)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, z = int(dy < 0), int(dx < 0)
                pixels = (slice(2 * y + dy, 2 * shape[-2] + dy, 2),
                          slice(2 * z + dx, 2 * shape[-1] + dx, 2))
                values = x[(..., *pixels)]
                out = (..., slice(y, y + values.shape[-2]), slice(z, z + values.shape[-1]))
                take = (pos[out] < 0) | (values > peak[out]) | values.isnan()
                peak[out] = torch.where(take, values, peak[out])
                pos[out] = torch.where(take, grid[pixels], pos[out])
        return peak if name == "max_pool2d" else (peak, pos)

    if name in ("rotary_embedding_flat", "rotary_embedding_equivalent_index"):
        cos, sin = args
        # The two gather formulations implement the same rotation. Use
        # adjacent planes and broadcasting here, preserving low-precision products.
        low, high = x.reshape(len(cos), -1, x.shape[-1]).chunk(2, dim=-1)
        c, s = cos[:, None, :], sin[:, None, :]
        if ideal:
            low, high, c, s = map(wide, (low, high, c, s))
        return torch.stack((low * c - high * s, high * c + low * s), -2).flatten(0, 1)
    if name == "rotary_embedding_bf16":
        pair = torch.complex(*wide(x).chunk(2, dim=-1))
        phase = torch.complex(*map(wide, args))[None, :, None, :]
        rotated = pair * phase
        return emit(torch.cat((rotated.real, rotated.imag), dim=-1))

    if name == "alternating_signed_indices":
        columns = torch.arange(x.shape[1], dtype=torch.int32)
        out = columns.repeat(x.shape[0], 1)
        out[1::2].neg_()
        return out
    if name == "boolean_reduction":
        ids = torch.arange(x.shape[1])
        flags = int((ids == 0).any()) + 2 * int((ids >= 0).all())
        return torch.full((x.shape[0],), flags, dtype=torch.int32)
    if name == "dropout":
        # Unsigned arithmetic avoids relying on a Python signed overflow.
        import numpy as np

        seed, p, scale = args
        bits = np.arange(x.numel(), dtype=np.uint32)
        bits *= np.uint32(1103515245)
        bits += np.uint32(seed & 0xFFFFFFFF)
        for shift in (-16, 8, -4):
            bits ^= ((bits.view(np.int32) >> -shift).view(np.uint32) if shift < 0 else bits << shift)
        coin = (bits & 0x7fffffff).astype("f") / np.float32(2147483647)
        keep = torch.from_numpy(coin > np.float32(p)).reshape(x.shape)
        return torch.where(keep, x * x.new_tensor(scale), 0.)
    if name == "flaggems_addcmul":
        scale, bias = args
        product = (wide(x) * wide(scale).unsqueeze(-1)).to(x.dtype)
        return (wide(product) + wide(bias).unsqueeze(-1)).to(x.dtype)
    if name == "flaggems_logsumexp":
        v = wide(x)
        m = torch.max(v, dim=-1).values
        return m + torch.exp(v - m[:, None]).sum(-1).log()
    if name == "flaggems_softmax_backward":
        p, grad = map(wide, data)
        # Accumulate the mathematical projection independently of both
        # libraries. A float32 batched GEMV can itself lose the low bits
        # through a long serial accumulation, especially near cancellation.
        dot = (p.double() * grad.double()).sum(-1, keepdim=True)
        return p * (grad - dot.to(p.dtype))
    if name in ("flaggems_transpose_copy", "matrix_transpose_product_domains", "matrix_transpose_scalar_domains"):
        return torch.einsum("mn->nm", x).clone()
    if name == "fused_add_rms_norm":
        residual, weight, _, eps, offset = args
        combined = (wide(x) + wide(residual)).to(x.dtype)
        y = F.rms_norm(wide(combined), (x.shape[-1],), wide(weight) + offset, eps)
        return emit(y), combined
    if name == "gelu":
        v = wide(x)
        return emit(.5 * v * (1 + torch.tanh((2 / torch.pi) ** .5 * (v + .044715 * v.pow(3)))))
    if name == "grouped_query_head_add":
        return x + args[0].repeat_interleave(x.shape[0] // args[0].shape[0], dim=0)
    if name == "integer_log2_floor":
        return torch.log2(x.double()).floor().to(x.dtype)
    if name == "paired_sum_product":
        # Preserve summation before the final addition.
        return wide(x) + wide(args[0]) + wide(x) * wide(args[0])
    if name in ("rms_norm_bf16", "rms_norm_f32"):
        weight = wide(args[0]) if len(args) == 3 else None
        return emit(F.rms_norm(wide(x), (x.shape[-1],), weight, args[-1]))
    if name == "shifted_row_copy":
        return x.roll(-1, 0)
    if name == "roll_rows_forward":
        return x.roll(-4096, 0)
    if name == "swiglu_backward":
        a, b = map(wide, args)
        beta = torch.special.expit(a)
        return emit(wide(x) * b * beta * (1 + a * (1 - beta))), emit(wide(x) * F.silu(a))
    if name == "swiglu_forward_helper":
        gate, up = map(wide, data)
        return emit(gate * up / (1 + torch.exp(-gate)))
    if name == "weighted_layer_norm_second_moment":
        weight, bias, _, eps = args
        return F.layer_norm(wide(x), (x.shape[-1],), wide(weight), wide(bias), eps)
    if name in ("batched_gemm_nt", "batched_gemm_tn", "batched_gemm_tt"):
        a, b = map(wide, data)
        pattern = {"nt": "bmk,bnk->bmn", "tn": "bkm,bkn->bmn", "tt": "bkm,bnk->bmn"}
        return emit(torch.einsum(pattern[name[-2:]], a, b))
    if name == "matrix_vector":
        return torch.sum(wide(x) * wide(args[0])[None, :], 1)
    if name == "vector_matrix":
        return torch.sum(wide(x)[:, None] * wide(args[0]), 0)
    if name == "vector_outer":
        return wide(x)[:, None] * wide(args[0])[None, :]
    if name == "vector_dot":
        return emit((x.double() * args[0].double()).sum().reshape(1))
    if name == "gated_dual_gemm":
        gate, value = torch.matmul(wide(x), torch.stack([wide(w) for w in args]))
        return emit(torch.clamp_min(gate, 0.) * value)
    if name == "qkv_projection":
        return emit(torch.einsum("mk,pkn->pmn", wide(x), wide(args[0])))
    if name == "gemm_loop_interchange":
        return emit(torch.einsum("mk,kn->mn", wide(x), wide(args[0])))
    if name in ("stable_softmax_online", "streamed_online_softmax",
                "streamed_online_softmax_f16", "streamed_online_softmax_inline"):
        return emit(torch.softmax(wide(x), dim=-1))
    if name in ("embedding_lookup_f32", "index_select"):
        return F.embedding(args[0].long(), x)
    if name == "scalar_table_lookup":
        return args[0].index_select(0, x.long())
    if name == "silu_and_mul_packed":
        gate, up = wide(x).chunk(2, dim=-1)
        return emit(F.silu(gate) * up)
    raise KeyError(name)

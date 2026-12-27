"""Independent untimed arithmetic for the structured CPU comparisons."""

import torch


def uniform(seed, count):
    # Generate entire groups of four words. Avoid allocating four counters per draw.
    a = torch.arange((count + 3) // 4, dtype=torch.int64)
    b = c = d = torch.zeros_like(a)
    mask = 2**32 - 1
    x, y = seed & mask, seed >> 32
    for _ in range(10):
        p, q = a * 0xD2511F53, c * 0xCD9E8D57
        a, b, c, d = (((q >> 32) ^ b ^ x) & mask, q & mask, ((p >> 32) ^ d ^ y) & mask, p & mask)
        x, y = (x + 0x9E3779B9) & mask, (y + 0xBB67AE85) & mask
    return (torch.stack([a, b, c, d], -1).flatten()[:count] >> 8).float() * 2.0**-24


def evaluate(name, data, *, ideal=False):
    dt = torch.float64 if ideal else torch.float32

    def emit(x, dtype):
        return x if ideal else x.to(dtype)

    if name == "fp8_e5m2_gemm":
        a, b = data
        return emit(torch.einsum("ik,jk->ij", a.to(dt), b.to(dt)), a.dtype)
    if name == "barrier_option_paths":
        seed, initial, strike, barrier, drift, vol = data
        up = uniform(seed, 262144 * 64).view(-1, 64) >= 0.5
        factors = (drift + torch.where(up, vol, -vol).to(dt)).exp()
        price = torch.full((len(up),), initial, dtype=dt)
        high = torch.zeros_like(price)
        for factor in factors.unbind(1):
            price *= factor
            high = torch.maximum(high, price)
        return (price - strike).relu().masked_fill(high >= barrier, 0.0)
    if name == "dropout_residual_rms_norm":
        from ..oracle import author_round

        x, r, w, dy, carry, seed, keep, scale, inv, eps, bias = data
        mask = (uniform(seed, x.numel()).view_as(x) < keep).to(dt)
        z = author_round(x.to(dt) * mask * scale + r.to(dt), x.dtype)
        values = z.to(dt)
        norm = (values.square().sum(1, True) * inv + eps).rsqrt()
        normalized = values * norm
        gain = w.to(dt) + bias
        adj = dy.to(dt) * gain
        grad = norm * (adj - normalized * (adj * normalized).sum(1, True) * inv) + carry.to(dt)
        return tuple(emit(t, x.dtype) for t in (normalized * gain, values, grad * mask * scale, grad))
    if name == "mhc_pre":
        x, w, scale, base = data
        flat = x.to(dt).flatten(1)
        mixed = (flat @ w.bfloat16().to(dt).T) / (flat.square().mean(1, True) + 1e-6).sqrt()
        pre, post, core = [
            part * s + b for part, s, b in zip(mixed.split([4, 4, 16], 1), scale, base.split([4, 4, 16]))
        ]
        t = core.view(-1, 4, 4).softmax(-1) + 1e-6
        for axis in [-2] + [-1, -2] * 9:
            t = t / (t.sum(axis, True) + 1e-6)
        z = torch.einsum("bhd,bh->bd", x.to(dt), pre.sigmoid() + 1e-6)
        return post.sigmoid(), t, emit(z, x.dtype)
    if name in ("linear_attention_forward", "linear_attention_backward"):
        q, k, v, *dy, scale = data
        output = [torch.empty_like(z, dtype=dt) for z in ((q, k, v) if dy else (v,))]
        final = torch.empty(q.size(0), q.size(2), q.size(3), v.size(3), dtype=dt)
        for h in range(q.size(2)):
            a, b, c = [z[:, :, h].to(dt) for z in (q, k, v)]
            rows = (a @ b.mT).tril() * scale
            if dy:
                g = dy[0][:, :, h].to(dt)
                adj = (g @ c.mT).tril() * scale
                output[0][:, :, h], output[1][:, :, h], output[2][:, :, h] = (
                    adj @ b,
                    adj.mT @ a,
                    rows.mT @ g,
                )
            else:
                output[0][:, :, h] = rows @ c
                final[:, h] = b.mT @ c
        return tuple(output) if dy else (output[0], final)
    if name == "causal_conv1d_backward":
        x, w, dy = [v.to(dt) for v in data]
        taps = w.size(1)
        grad = torch.nn.functional.pad(dy, (0, taps - 1)).unfold(2, taps, 1)
        dx = torch.einsum("bctk,ck->bct", grad, w.flip(1))
        inputs = torch.nn.functional.pad(x, (taps - 1, 0)).unfold(2, taps, 1)
        dw = torch.einsum("bctk,bct->ck", inputs, dy)
        return emit(dx, data[0].dtype), dw, dy.sum((0, 2))
    if name == "conv2d_nhwc":
        x, w = data
        out = torch.empty(*x.shape[:3], w.size(3), dtype=dt)
        for i, image in enumerate(x.to(dt)):
            padded = torch.nn.functional.pad(image, (0, 0, 1, 1, 1, 1))
            out[i] = torch.einsum(
                "hwrsc,rscn->hwn", padded.unfold(0, 3, 1).unfold(1, 3, 1).permute(0, 1, 3, 4, 2), w.to(dt)
            )
        return emit(out, x.dtype)
    if name == "block_sparse_gemm":
        a, b, mask = data
        height, width, depth = (
            a.size(0) // mask.size(0),
            b.size(1) // mask.size(1),
            a.size(1) // mask.size(2),
        )
        out = torch.empty(a.size(0), b.size(1), dtype=dt)
        columns = b.to(dt).split(width, 1)
        for i, rows in enumerate(a.to(dt).split(height)):
            for j, cols in enumerate(columns):
                use = mask[i, j].bool().repeat_interleave(depth)
                out[i * height : (i + 1) * height, j * width : (j + 1) * width] = rows[:, use] @ cols[use]
        return emit(out, a.dtype)
    if name == "sparse_2to4_gemm":
        a, meta, b = data
        slot = ((meta.int()[..., None] >> (torch.arange(8) * 2)) & 3).flatten(1)
        dest = slot.long() + (torch.arange(a.size(1)) // 2) * 4
        dense = torch.zeros(len(a), len(b), dtype=dt).scatter_(1, dest, a.to(dt))
        return dense @ b.to(dt)
    if name == "deepgemm_fp8_2xacc":
        a, b, sa, sb = data
        out = torch.zeros(len(a), len(b), dtype=dt)
        for g in range(a.size(1)):
            out += (a[:, g].to(dt) @ b[:, g].to(dt).T) * sa[:, g, None] * sb[:, g].repeat_interleave(128)
        return emit(out, torch.bfloat16)
    if name == "dequant_bf16_fp4":
        a, p = data
        word = p[:, 0::2].int() * 256 + p[:, 1::2].int()
        bits = [word << shift for shift in (0, 3, 6)]
        bits.append(((word << 1) & 32768) | ((word >> 3) & 384) | ((word >> 7) & 64))
        encoded = torch.stack(bits, -1).flatten(1)
        table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=dt)
        weights = table[(encoded.long() >> 6) & 7]
        weights.masked_scatter_((encoded & 32768) != 0, -weights[(encoded & 32768) != 0])
        return emit(a.to(dt) @ weights.T, torch.bfloat16)
    raise KeyError(name)

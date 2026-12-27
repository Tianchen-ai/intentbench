"""Geometry and independent, unsplit probabilities for the submitted context operators."""

SHAPES = {
    "block_causal_attention": ("float16", (2, 4096, 16, 128), 0.05, 0.02),
    "varlen_block_causal_attention": ("float16", ((4096, 3840, 3584, 3328), 16, 128), 0.05, 0.02),
    "native_sparse_attention": ("float16", (2, 4096, 32, 4, 128), 0.05, 0.02),
    "varlen_gqa_decode_with_sink_logits": (
        "float16",
        (tuple(4096 - i * 64 for i in range(16)), 32, 8, 64),
        0.05,
        0.02,
    ),
    "block_sparse_gqa_decode": ("float16", (8, 32, 8, 8192, 128, 128, 4), 0.05, 0.05),
    "continuous_gqa_decode": ("float16", (32, 32, 8, 8192, 128), 0.05, 0.02),
    "flash_varlen_gqa_prefill": (
        "float16",
        (32, 8, 128, (4096, 3968, 3840, 3712, 3584, 3456, 3328, 3200)),
        0.05,
        0.02,
    ),
    "paged_gqa_decode_attention": (
        "float16",
        (32, 8, 128, 64, (8191, 7937, 7683, 7429, 7175, 6921, 6667, 6413)),
        0.03,
        0.0,
    ),
    "paged_mla_decode": ("float16", (32, 128, 8192, 128, 64, 64), 0.05, 0.05),
    "paged_mla_decode_partials": ("float16", (8, 128, 8192, 512, 64, 16), 0.05, 0.05),
    "attention_sink_prefill": ("bfloat16", (1, 32, 8, 4096, 128), 0.05, 0.02),
    "attention_sink_decode": ("bfloat16", (32, 32, 8, 8192, 128), 0.1, 0.05),
    "gemma_decode": ("bfloat16", (32, 32, 8, 8192, 128), 0.1, 0.05),
    "gemma_gqa_prefill": ("bfloat16", (2, 32, 8, 4096, 128), 0.05, 0.02),
    "mla_prefill": ("float16", (1, 128, 1, 2048, 128, 64), 0.05, 0.02),
    "absorbed_mla_prefill": ("float16", (1, 8, 512, 512, 64), 0.04, 0.0),
    "absorbed_mla_decode": ("float16", (8, 64, 8192, 512, 64), 0.05, 0.02),
    "splitk_mla_decode": ("float16", (8, 64, 8192, 512, 64), 0.1, 0.05),
    "merge_context": ("bfloat16", (8, 32, 16, 128), 0.05, 0.02),
}


def tensors(source, spec, rand, device):
    import torch

    name = spec.symbol
    if name == "block_causal_attention":
        return (*[rand(*spec.shape) for _ in range(3)], spec.shape[-1] ** -0.5)
    if name in ("varlen_block_causal_attention", "varlen_gqa_decode_with_sink_logits"):
        lengths, h, *other, d = spec.shape
        offsets = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0).int()
        if not other:
            return (*[rand(sum(lengths), h, d) for _ in range(3)], offsets, d**-0.5)
        (kv,) = other
        return (
            rand(len(lengths), h, d),
            rand(sum(lengths), kv, d),
            rand(sum(lengths), kv, d),
            offsets,
            torch.zeros(h, dtype=torch.float32),
            d**-0.5,
        )
    if name == "native_sparse_attention":
        b, n, h, kv, d = spec.shape
        ids = torch.arange(n // 64, dtype=torch.int32).expand(b, n, kv, -1).contiguous()
        return rand(b, n, h, d), rand(b, n, kv, d), rand(b, n, kv, d), ids, d**-0.5
    if name == "block_sparse_gqa_decode":
        b, h, kv, n, d, count, splits = spec.shape
        ids = (
            torch.arange(n // 32 - 1, n // 32 - count - 1, -1, dtype=torch.int32)
            .expand(b, kv, -1)
            .contiguous()
        )
        cuts = torch.arange(0, count + 1, count // splits, dtype=torch.int32)
        return (
            rand(b, h, d),
            rand(b, n, kv, d),
            rand(b, n, kv, d),
            ids,
            torch.full((b,), n, dtype=torch.int32),
            cuts,
            d**-0.5,
        )
    if name == "continuous_gqa_decode":
        b, h, kv, n, d = spec.shape
        return (
            rand(b, h, d),
            rand(b, n, kv, d),
            rand(b, n, kv, d),
            torch.ones(b, n, kv, dtype=torch.uint8),
            d**-0.5,
        )
    if name == "flash_varlen_gqa_prefill":
        h, kv, d, lengths = spec.shape
        seq = torch.tensor(lengths, dtype=torch.int32)
        offsets = torch.cat((seq.new_zeros(1), seq.cumsum(0).int()))
        return (
            rand(sum(lengths), h, d),
            rand(sum(lengths), kv, d),
            rand(sum(lengths), kv, d),
            seq,
            offsets,
            d**-0.5,
        )
    if name == "paged_gqa_decode_attention":
        h, kv, d, page, lengths = spec.shape
        seq = torch.tensor(lengths, dtype=torch.int32)
        counts = (seq + page - 1) // page
        offsets = torch.cat((seq.new_zeros(1), counts.cumsum(0).int()))
        n = int(offsets[-1])
        table = torch.randperm(n).int()
        return (
            rand(len(seq), h, d) * 0.5,
            rand(n, page, kv, d) * 0.5,
            rand(n, page, kv, d) * 0.5,
            offsets,
            table,
            seq,
            d**-0.5,
        )
    if name in ("paged_mla_decode", "paged_mla_decode_partials"):
        b, h, n, d, r, page = spec.shape
        count = b * n // page
        return (
            rand(b, h, d),
            rand(b, h, r),
            rand(count, page, 1, d),
            rand(count, page, 1, r),
            torch.arange(0, count + 1, n // page, dtype=torch.int32),
            torch.arange(count, dtype=torch.int32),
            torch.full((b,), n, dtype=torch.int32),
            (d + r) ** -0.5,
        )
    if name == "merge_context":
        return rand(*spec.shape), torch.randn(spec.shape[:-1], device=device)
    if name == "mla_prefill":
        b, h, kv, n, d, r = spec.shape
        q, qr, k = rand(b, h, n, d), rand(b, h, n, r), rand(b, kv, n, d)
        if source == "cutile":
            v, kr = rand(b, kv, n, d), rand(b, 1, n, r)
        else:
            kr, v = rand(b, 1, n, r), rand(b, kv, n, d)
        return q, qr, k, kr, v, (d + r) ** -0.5
    if name in ("absorbed_mla_decode", "splitk_mla_decode", "absorbed_mla_prefill"):
        b, h, n, d, r = spec.shape
        if name == "absorbed_mla_prefill":
            return (
                rand(b, n, h, d) * 0.1,
                rand(b, n, h, r) * 0.1,
                rand(b, n, d) * 0.1,
                rand(b, n, r) * 0.1,
                192**-0.5,
            )
        return rand(b, h, d), rand(b, h, r), rand(b, n, d), rand(b, n, r), (d + r) ** -0.5
    b, h, kv, n, d = spec.shape
    if name == "attention_sink_decode":
        return (
            rand(b, h, d),
            rand(b, n, kv, d),
            rand(b, n, kv, d),
            rand(h),
            torch.tensor([n - 1], dtype=torch.int32, device=device),
            d**-0.5,
        )
    q, k, v = rand(b, h, 1 if name == "gemma_decode" else n, d), rand(b, kv, n, d), rand(b, kv, n, d)
    if name == "attention_sink_prefill":
        return q, k, v, rand(h), d**-0.5
    return q, k, v, d**-0.5, 1024, 50.0


def probabilities(name, data):
    import math
    import torch

    if name in ("block_causal_attention", "varlen_block_causal_attention"):
        q, k, v, *offsets, scale = data
        out = torch.empty_like(q)
        spans = (
            [slice(int(a), int(b)) for a, b in zip(offsets[0][:-1], offsets[0][1:])]
            if offsets
            else range(len(q))
        )
        for span in spans:
            size = len(q[span])
            half = size // 2
            for base in (0, half):
                for i in range(0, half, 64):
                    rows = slice(base + i, base + min(i + 64, half))
                    cols = list(range(i, min(i + 64, half))) if not base else []
                    cols.extend(range(half, min(size, half + i + (64 if base else 0))))
                    scores = q[span][rows].transpose(0, 1).float() @ k[span][cols].permute(1, 2, 0).float()
                    value = (scores * scale).softmax(-1) @ v[span][cols].transpose(0, 1).float()
                    out[span][rows] = value.transpose(0, 1)
        return out
    if name == "native_sparse_attention":
        # The submitted selection covers every block once, in ascending order.
        q, k, v, ids, scale = data
        assert torch.equal(ids, torch.arange(k.size(1) // 64, dtype=ids.dtype).expand_as(ids))
        out = torch.empty_like(q)
        group = q.size(2) // k.size(2)
        for h in range(q.size(2)):
            out[:, :, h] = torch.nn.functional.scaled_dot_product_attention(
                q[:, :, h].float(),
                k[:, :, h // group].float(),
                v[:, :, h // group].float(),
                is_causal=True,
                scale=scale,
            )
        return out
    if name == "block_sparse_gqa_decode":
        q, k, v, ids, lengths, _, scale = data
        out = torch.empty_like(q)
        group = q.size(1) // k.size(2)
        for b in range(q.size(0)):
            for i in range(k.size(2)):
                pick = torch.isin(torch.arange(k.size(1)) // 32, ids[b, i]) & (
                    torch.arange(k.size(1)) < lengths[b]
                )
                heads = slice(i * group, (i + 1) * group)
                score = (q[b, heads].double() @ k[b, pick, i].double().T) * scale
                out[b, heads] = score.softmax(-1) @ v[b, pick, i].double()
        return out
    if name == "varlen_gqa_decode_with_sink_logits":
        q, k, v, offsets, sink, scale = data
        group = q.size(1) // k.size(1)
        out, logs = torch.zeros_like(q), torch.zeros(*q.shape[:2], 64)
        for b, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            if hi == lo:
                continue
            query = q[b].double().unflatten(0, (-1, group))
            score = torch.einsum("hgk,thk->hgt", query, k[lo:hi].double()) * scale
            weights = (score - score.amax(-1, keepdim=True)).exp()
            weights /= weights.sum(-1, keepdim=True) + sink.reshape(-1, group, 1)
            out[b] = torch.einsum("hgt,thv->hgv", weights, v[lo:hi].double()).flatten(0, 1)
            for j, p in enumerate(weights.split(64, -1)):
                logs[b, :, j] = p.amax(-1).flatten()
        return out, logs

    if name == "continuous_gqa_decode":
        q, k, v, mask, scale = data
        group = q.size(1) // k.size(2)
        results = []
        for query, keys, values, valid in zip(q, k, v, mask, strict=True):
            scores = torch.einsum("hd,thd->ht", query.double(), keys.repeat_interleave(group, 1).double())
            prob = (scores * scale).masked_fill(~valid.mT.repeat_interleave(group, 0).bool(), -torch.inf)
            results.append(
                torch.einsum(
                    "ht,thv->hv", prob.softmax(-1).nan_to_num(), values.repeat_interleave(group, 1).double()
                )
            )
        return torch.stack(results).to(q.dtype)
    if name == "flash_varlen_gqa_prefill":
        q, k, v, lengths, offsets, scale = data
        pieces = []
        for i, n in enumerate(lengths.tolist()):
            span = slice(int(offsets[i]), int(offsets[i]) + n)
            group = q.size(1) // k.size(1)
            # Form one query head at a time, within its own sequence.
            positions = torch.arange(n)
            rows = q.new_empty((n, q.size(1), v.size(-1)))
            for h in range(q.size(1)):
                head = h // group
                scores = q[span, h].float() @ k[span, head].float().T * scale
                scores.masked_fill_(positions[:, None] < positions, -torch.inf)
                rows[:, h] = scores.softmax(1) @ v[span, head].float()
            pieces.append(rows)
        return torch.cat(pieces)
    if name in ("paged_mla_decode", "paged_mla_decode_partials"):
        q, qr, k, kr, offsets, table, lengths, scale = data
        out = []
        for i, n in enumerate(lengths.tolist()):
            query = torch.cat((q[i], qr[i]), -1).double()
            pages = table[offsets[i] : offsets[i + 1]].long()
            keys = torch.cat((k[pages], kr[pages]), -1).flatten(0, 1)[:n, 0].double()
            out.append(((query @ keys.T) * scale).softmax(-1) @ keys[:, : q.size(-1)])
        return torch.stack(out).to(q.dtype)
    if name == "paged_gqa_decode_attention":
        q, k, v, offsets, pages, lengths, scale = data
        out = []
        for i, n in enumerate(lengths.tolist()):
            indices = pages[offsets[i] : offsets[i + 1]].long()
            a, b = [t[indices].flatten(0, 1)[:n].double() for t in (k, v)]
            query = q[i].double().unflatten(0, (a.size(1), -1))
            scores = torch.einsum("hgd,thd->hgt", query, a) * scale
            out.append(torch.einsum("hgt,thv->hgv", scores.softmax(-1), b).flatten(0, 1))
        return torch.stack(out).to(q.dtype)

    if name == "merge_context":
        p, lse = data
        return ((lse.float() * math.log(2)).softmax(-1)[..., None] * p.float()).sum(2).to(p.dtype)
    if name in ("absorbed_mla_decode", "splitk_mla_decode"):
        q, qr, k, kr, scale = data
        scores = torch.cat((q, qr), -1).float() @ torch.cat((k, kr), -1).float().mT
        return ((scores * scale).softmax(-1) @ k.float()).to(q.dtype)
    sink = cap = None
    if name == "absorbed_mla_prefill":
        q, qr, k, kr, scale = data
        q, qr, k, kr = q.transpose(1, 2), qr.transpose(1, 2), k[:, None], kr[:, None]
        v = k
    elif name == "mla_prefill":
        q, qr, k, kr, v, scale = data
    elif name == "attention_sink_decode":
        q, k, v, sink, start, scale = data
        q, k, v = q.unsqueeze(2), k.transpose(1, 2), v.transpose(1, 2)
    elif name == "attention_sink_prefill":
        q, k, v, sink, scale = data
    else:
        q, k, v, scale, window, cap = data
    if name in ("absorbed_mla_prefill", "mla_prefill"):
        q = torch.cat((q, qr), -1)
        k = torch.cat((k, kr.expand(-1, k.size(1), -1, -1)), -1)
    offset = {"gemma_decode": k.size(2) - 1}.get(name, 0)
    if name == "attention_sink_decode":
        offset = start[0]
    cols = torch.arange(k.size(2), device=k.device)
    result = q.new_empty((*q.shape[:-1], v.size(-1)))
    group = q.size(1) // k.size(1)
    for head in range(k.size(1)):
        hs = slice(group * head, group * (head + 1))
        keys = k[:, head : head + 1].float().mT
        values = v[:, head : head + 1].float()
        for i in range(0, q.size(2), 64):
            block = q[:, hs, i : i + 64].float()
            scores = (block @ keys) * scale
            rows = offset + torch.arange(i, i + block.size(2), device=q.device)[:, None]
            visible = rows >= cols
            if cap is not None:
                visible &= cols >= rows - window
                scores = cap * (scores / cap).tanh()
            scores.masked_fill_(~visible, -torch.inf)
            if sink is not None:
                extra = sink[hs].float()[None, :, None, None].expand_as(scores[..., :1])
                scores = torch.cat((scores, extra), -1)
            result[:, hs, i : i + 64] = scores.softmax(-1)[..., : k.size(2)] @ values
    if name == "absorbed_mla_prefill":
        return result.transpose(1, 2)
    if name == "attention_sink_decode":
        return result.reshape(len(result), 1, -1)
    return result

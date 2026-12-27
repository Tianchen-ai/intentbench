"""Untimed per-position derivative of selected latent attention."""

import torch


def gradient(q, kv, dy, ids, out, logs, scale):
    width = q.size(2) // kv.size(2)
    dq = torch.empty_like(q)
    dkv = torch.zeros_like(kv, dtype=torch.float32)
    for b in range(len(q)):
        for g in range(kv.size(2)):
            hs = slice(g * width, (g + 1) * width)
            for row in range(q.size(1)):
                raw = ids[b, row, g]
                indices = raw[(raw >= 0) & (raw <= row) & (raw < kv.size(1))].long()
                if not len(indices):
                    # Empty support contributes no dKV. Project the empty
                    # dQ through the saved forward value, including 0 * NaN.
                    delta = (out[b, row, hs].float() * dy[b, row, hs].float()).sum(-1, True)
                    dq[b, row, hs] = 0.0 * delta
                    continue
                query = q[b, row, hs].float()
                grad = dy[b, row, hs].float()
                selected = kv[b, indices, g].float()
                p = ((query @ selected.T) * scale).softmax(-1)
                dp = grad @ selected[:, : dy.size(-1)].T
                inner = (out[b, row, hs].float() * grad).sum(-1, True)
                ds = (p * (dp - inner) * scale).bfloat16().float()
                dq[b, row, hs] = ds @ selected
                values = ds.T @ query
                values[:, : dy.size(-1)] += p.bfloat16().float().T @ grad
                dkv[b, :, g].index_add_(0, indices, values)
    return dq, dkv.bfloat16()

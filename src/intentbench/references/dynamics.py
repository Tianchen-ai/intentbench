"""Independent definitions for state, ragged and neighborhood operators."""

import torch
from torch.nn import functional as F

from .state_space import chunk_scan


def _delta(query, key, value, gate, beta, scale, *, ideal):
    # Per-head rank-one update in wide precision, no chunk solves.
    b, t, h, k = query.shape
    v = value.size(-1)
    state = torch.zeros((b * h, k, v), dtype=torch.float64)
    output = torch.empty_like(value, dtype=torch.float64)
    q, a, y, g, r = [x.double().transpose(0, 1).reshape(t, b * h, -1) for x in (query, key, value, gate, beta)]
    for i in range(t):
        old = state * g[i].exp()[..., None]
        estimate = torch.bmm(a[i][:, None], old).squeeze(1)
        step = (y[i] - estimate) * r[i]
        state = torch.baddbmm(old, a[i][..., None], step[:, None])
        output[:, i] = (torch.bmm(q[i][:, None], state) * scale).reshape(b, h, v)
    final = state.reshape(b, h, k, v)
    return (output, final) if ideal else (output.to(value.dtype), final.float())


def _causal(q, k, v, scale, *, ideal):
    # Bound the oracle working set. Query rows use absolute positions even
    # when split into panels. No model-specific code or fused SDPA call.
    output = torch.empty_like(q, dtype=torch.float64 if ideal else q.dtype)
    columns = torch.arange(k.size(2))
    group = q.size(1) // k.size(1)
    for batch in range(q.size(0)):
        keys, values = k[batch].double().mT, v[batch].double()
        for begin in range(0, q.size(2), 256):
            end = min(q.size(2), begin + 256)
            queries = q[batch, :, begin:end].unflatten(0, (-1, group)).double()
            score = (queries @ keys[:, None, :, :end]) * scale
            mask = columns[:end][None, :] > torch.arange(begin, end)[:, None]
            prob = score.masked_fill_(mask, -torch.inf).softmax(-1)
            out = (prob @ values[:, None, :end]).flatten(0, 1)
            output[batch, :, begin:end] = out
    return output


def evaluate(name, data, *, ideal=False):
    x, *args = data

    def emit(t, dtype=x.dtype):
        return t if ideal else t.to(dtype)

    if name.startswith("mamba_chunk_scan"):
        return chunk_scan(*data, ideal=ideal)
    if name.startswith("mamba_chunk_state"):
        values, dt, decay = args
        chunks, width = dt.shape[-2:]
        heads = values.size(2)
        result = []
        for c in range(chunks):
            sl = slice(c * width, (c + 1) * width)
            basis = x[:, sl].double().repeat_interleave(heads // x.size(2), 2).transpose(1, 2)
            scale = (decay[:, :, c, -1:].double() - decay[:, :, c].double()).exp() * dt[:, :, c].double()
            if not ideal and x.dtype == torch.float16:
                scale = scale.half().double()
            weighted = emit(basis * scale[..., None]).double()
            lhs = values[:, sl].double().transpose(1, 2).mT
            result.append(lhs @ weighted)
        return emit(torch.stack(result, 1), dt.dtype)
    if name == "mamba_state_passing":
        decay, initial = args
        state = initial.double()
        trace = [state]
        for i, block in enumerate(x.unbind(1)):
            state = state * decay[:, :, i, None].double().exp() + block.double()
            trace.append(state)
        return emit(torch.stack(trace[:-1], 1)), emit(state)
    if name in ("recurrent_gated_delta_fwd", "chunk_gated_delta"):
        return _delta(*data, ideal=ideal)
    if name in ("flash_attention_f16", "flash_gqa_attention_f16", "flash_attention_bf16"):
        return _causal(*data, ideal=ideal)
    if name == "jagged_mean":
        offsets, = args
        return emit(torch.stack([x[lo:hi].double().mean(0) for lo, hi in zip(offsets[:-1], offsets[1:])]))
    if name == "selective_state_scan":
        decay, drive = args
        state = torch.zeros(x.size(0), dtype=torch.float64)
        result = []
        for gain, value in zip(decay.double().T, (drive.double() * x.double()).T):
            state = torch.addcmul(value, gain, state)
            result.append(state)
        return emit(torch.stack(result, 1))
    if name == "csr_spmv":
        ids, vals, vector = args
        rows = torch.arange(x.numel() - 1).repeat_interleave(x.diff().long())
        out = vals.double().new_zeros(x.numel() - 1)
        out.index_add_(0, rows, vals.double() * vector[ids.long()].double())
        return emit(out, vals.dtype)
    if name.startswith("ragged_grouped_gemm"):
        offsets, weights = args
        blocks = []
        for i, bank in enumerate(weights):
            part = x[offsets[i]:offsets[i + 1]].double()
            blocks.append(emit(torch.einsum("tk,kn->tn", part, bank.double())))
        return torch.cat(blocks, 0)
    if name in ("causal_conv1d", "causal_conv1d_bf16"):
        w, bias = args
        width = w.size(1)
        out = bias.double()[None, :, None].expand_as(x).clone()
        for i in range(width):
            begin = width - 1 - i
            out[..., begin:].addcmul_(x[..., :x.size(-1) - begin].double(), w[:, i, None].double())
        return emit(out / (1. + (-out).exp()))
    if name == "flaggems_conv1d":
        w, = args
        return emit(F.conv1d(x.double()[:, None], w.double()[None, None], padding=w.numel() // 2)[:, 0])
    if name == "compact_nonzero":
        output = torch.full_like(x, -1, dtype=torch.int32)
        lengths = []
        for row, values in enumerate(x):
            cols = torch.where(values != 0)[0]
            output[row, :cols.numel()] = cols.int()
            lengths.append(cols.numel())
        return output, torch.tensor(lengths, dtype=torch.int32)
    if name in ("ordered_prefix", "ordered_prefix_nested"):
        # The author specifies a sequential binary32 recurrence.
        y = torch.zeros(x.size(0), dtype=torch.float64 if ideal else x.dtype)
        trace = []
        for item in x.flatten(1).T:
            y = y + item
            trace.append(y)
        return torch.stack(trace, 1).reshape_as(x)
    if name in ("conv2d", "conv2d_reduce_order"):
        w, = args
        dy, dx = (size // 2 for size in w.shape)
        win = F.pad(x.double(), (dx, dx, dy, dy)).unfold(1, w.size(0), 1).unfold(2, w.size(1), 1)
        return emit(torch.einsum("byxij,ij->byx", win, w.double()))
    raise KeyError(name)

"""Independent mathematical checks for discrete choices and all continuous outputs."""
import torch


def _paths(scores, edges, ideal):
    # Max-plus dynamic program, evaluated destination-major. Keep the
    # prescribed FP32 decision at ties, even when reporting an ideal score.
    batch, length, _ = scores.shape
    value = scores[:, 0]
    precise = value.double()
    parents = []
    for step in range(1, length):
        choices = value.unsqueeze(1) + edges.T
        parent = choices.argmax(-1)
        best = choices.gather(-1, parent.unsqueeze(-1)).squeeze(-1)
        value = best + scores[:, step]
        parents.append(parent)
        if ideal:
            precise = (precise.unsqueeze(1) + edges.T.double()).amax(-1) + scores[:, step].double()
    state = value.argmax(-1, keepdim=True)
    states = [state]
    for parent in reversed(parents):
        state = parent.gather(1, state)
        states.append(state)
    return torch.cat(states[::-1], 1).int(), (precise if ideal else value).amax(-1)


def _alignment(x, y):
    # Every cell on one anti-diagonal depends only on preceding diagonals.
    b, m = x.shape
    n = y.size(1)
    table = x.new_zeros((b, m + 1, n + 1))
    for k in range(2, m + n + 1):
        i = torch.arange(max(1, k - n), min(m, k - 1) + 1)
        j = k - i
        delta = (x[:, i-1] == y[:, j-1]).int() * 3 - 1
        matched = table[:, i-1, j-1] + delta
        gap = torch.maximum(table[:, i-1, j], table[:, i, j-1]) - 1
        table[:, i, j] = torch.maximum(matched, gap).clamp_min(0)
    return table.amax((1, 2))


def evaluate(name, data, *, ideal=False):
    x, *args = data
    if name == "greedy_nms":
        # Compare only with previously accepted boxes, keeping the same
        # float32 branch decisions when the IoU is exactly at the threshold.
        lo, hi = x.chunk(2, -1)
        area = (hi-lo).prod(-1)
        keep = torch.ones_like(area, dtype=torch.bool)
        for i in range(1, x.size(1)):
            a = torch.maximum(lo[:, :i], lo[:, i:i+1])
            b = torch.minimum(hi[:, :i], hi[:, i:i+1])
            inter = (b-a).clamp_min(0).prod(-1)
            iou = inter / (area[:, :i] + area[:, i:i+1] - inter)
            keep[:, i] = ~((iou > args[0]) & keep[:, :i]).any(1)
        return keep
    if name == "roi_align_center_sample":
        rois = args[0]
        lower = rois[:, 1:3]
        step = (rois[:, 3:5] - lower).clamp_min(1.) / 7
        centers = lower[:, None] + (torch.arange(7) + .5)[None, :, None] * step[:, None]
        height, width = x.shape[-2:]
        cx, cy = (centers.double() / torch.tensor([width-1, height-1]) * 2 - 1).unbind(-1)
        grid = torch.stack((cx[:, None, :].expand(-1, 7, 7), cy[:, :, None].expand(-1, 7, 7)), -1)
        out = torch.empty((len(rois), x.size(1), 7, 7), dtype=torch.float64)
        for b, plane in enumerate(x):
            slots = rois[:, 0].long() == b
            points = grid[slots].reshape(1, -1, 7, 2)
            sampled = torch.nn.functional.grid_sample(plane.double()[None], points,
                                                       padding_mode="border", align_corners=True)
            out[slots] = sampled[0].view(x.size(1), -1, 7, 7).transpose(0, 1)
        return out if ideal else out.float()
    if name == "radix2_fft":
        z = torch.fft.fft(torch.complex(x.double(), args[0].double()))
        return (z.real, z.imag) if ideal else (z.real.float(), z.imag.float())
    if name in ("nested_jagged_mean_pool", "nested_jagged_mean_pool_split", "nested_jagged_mean_pool_identity"):
        docs, offsets, *index, values = data
        if index:
            order, ids = index
            values = values.index_select(0, ids.long())
        tokens = list(values.double().split(offsets.diff().tolist()))
        sentences = torch.stack([row.mean(0) for row in tokens])
        if index:
            tokens = [tokens[i] for i in order.tolist()]
        documents = torch.stack([torch.cat(tokens[i:j]).mean(0)
                                 for i, j in zip(docs[:-1].tolist(), docs[1:].tolist())])
        return (sentences, documents) if ideal else (sentences.float(), documents.float())
    if name == "kmeans_assign":
        # Squared distances before any rounding into the output storage.
        distances = torch.cdist(x.double(), args[0].double(),
                                compute_mode="donot_use_mm_for_euclid_dist").square()
        d, labels = distances.min(-1)
        return labels.int(), d if ideal else d.float()
    if name == "sorted_nucleus_cutoff":
        prefix = x.double().cumsum(-1)
        threshold = torch.full((x.size(0), 1), args[0], dtype=torch.float64)
        stop = torch.searchsorted(prefix, threshold).flatten().int() + 1
        return (prefix if ideal else prefix.float()), stop
    if name == "insertion_top_k":
        order = x.argsort(dim=1, descending=True, stable=True)[:, :8]
        picked = x.gather(1, order)
        return (picked.double() if ideal else picked), order.int()
    if name == "viterbi":
        return _paths(*data, ideal)
    if name == "smith_waterman":
        return _alignment(*data)
    if name == "bitonic_sort":
        return (x.double() if ideal else x).sort(-1).values
    if name in ("mla_head_query_projection", "mla_head_value_projection"):
        y = x.transpose(1, 2).double() @ args[0].double().mT
        y = y.transpose(1, 2)
        return y if ideal else y.to(x.dtype)
    if name == "csr_spmm":
        offsets, columns, weights, rhs = data
        rows = torch.repeat_interleave(torch.arange(len(offsets) - 1), offsets.diff().long())
        coo = torch.sparse_coo_tensor(torch.stack((rows, columns.long())), weights.double(),
                                      (len(offsets) - 1, rhs.size(0)))
        y = torch.sparse.mm(coo, rhs.double())
        return y if ideal else y.float()
    raise KeyError(name)

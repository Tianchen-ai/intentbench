"""Direct masked contractions for state-space and delta-rule workloads."""
import torch


def chunk_scan(cb, x, dt, decay, basis, previous, residual, *, ideal=False):
    # One chunk at a time, independent of the scheduled rows/heads. Float64
    # keeps state and output error diagnostics separate from input storage.
    batch, chunks, groups, width, _ = cb.shape
    heads = x.size(2)
    h = torch.arange(heads, device=x.device) // (heads // groups)
    result = []
    for c in range(chunks):
        lo, end = c * width, min((c + 1) * width, x.size(1))
        n = end - lo
        a = decay[:, :, c, :n].double()
        b = basis[:, lo:end, h].double().transpose(1, 2)
        xs = x[:, lo:end].double().transpose(1, 2)
        carried = (b @ previous[:, c].double().mT) * a.exp()[..., None]
        coeff = cb[:, c, h, :n, :n].double() * (a[..., None] - a[..., None, :]).exp()
        coeff *= dt[:, :, c, None, :n].double()
        out = carried + coeff.tril() @ xs + xs * residual.double()[None, :, None, None]
        result.append(out.transpose(1, 2))
    y = torch.cat(result, 1)
    return y if ideal else y.to(x.dtype)

"""Single-query TMO attention on MLU370 including page gathering."""
from ..harness import attach_device_call
from ..model import PreparedCall, UnsupportedSignature


def paged_attention(data, device):
    import torch
    import torch_mlu  # noqa: F401
    import torch_mlu_ops as tmo

    query, keys, values, offsets, ids, lengths, _, scale = data
    batch = query.size(0)
    table = ids.reshape(batch, -1)
    block_count = table.size(1)
    if not torch.equal(offsets, torch.arange(batch + 1, dtype=offsets.dtype) * block_count):
        raise UnsupportedSignature("The dense table requires the same number of pages for every batch item.")
    maximum = int(lengths.max())
    if maximum > keys.shape[1] * block_count:
        raise UnsupportedSignature("A sequence is longer than its page table.")
    # Store each resident page in TMO's preferred order. Selecting the pages
    # and materializing the contiguous K and V views are part of every call.
    q = query.unsqueeze(1).contiguous().to(device)
    pages = table.flatten().contiguous().to(device)
    sizes = lengths.to(device)
    linear_tables = torch.arange(batch, dtype=torch.int32, device=device).view(batch, 1)

    def gather(cache):
        resident = cache.permute(0, 2, 1, 3).contiguous().to(device)
        _, heads, width, depth = resident.shape
        selected = resident.new_empty((pages.numel(), heads, width, depth))
        tiled = selected.view(batch, block_count, heads, width, depth).transpose(1, 2)
        contiguous = resident.new_empty((batch, heads, block_count * width, depth))
        destination = contiguous.view(batch, heads, block_count, width, depth)

        def collect():
            torch.index_select(resident, 0, pages, out=selected)
            destination.copy_(tiled)

        return contiguous, collect

    k, gather_k = gather(keys)
    v, gather_v = gather(values)
    out = q.new_empty((batch, 1, q.size(2), v.size(-1)))

    def launch():
        gather_k()
        gather_v()
        tmo.single_query_cached_kv_attn(q, k, v, out, linear_tables, sizes,
                                       None, None, None, maximum, -1, -1, scale, False, -1)

    return PreparedCall(launch, lambda: out.squeeze(1), device=device,
                        metadata={"library": "TMO + Torch-MLU", "page_gather_included": True,
                                  "reference_function": "single_query_cached_kv_attn",
                                  "reference_source": "implementations/tmo.py",
                                  "resident_layout": "page,head,slot,feature"})


def prepare(data, env):
    return attach_device_call(paged_attention(data, env.device))

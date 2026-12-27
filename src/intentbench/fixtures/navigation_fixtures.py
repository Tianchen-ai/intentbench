"""Search, dynamic programming and irregular linear algebra."""

import math
import torch


def greedy_nms():
    lo = torch.rand(32, 1024, 2) * .8
    size = torch.rand_like(lo) * .2 + .01
    return torch.cat((lo, lo + size), 2), .5


def roi_align_center_sample():
    features = torch.randn(8, 64, 128, 128)
    batch = torch.randint(0, 8, (2048, 1)).float()
    lo = torch.rand(2048, 2) * 112
    hi = torch.minimum(lo + (torch.rand(2048, 2) * 48 + 8), torch.tensor([127, 127]))
    return features, torch.cat((batch, lo, hi), 1)


def radix2_fft():
    real = torch.randn(1024, 1024)
    imag = torch.randn_like(real)
    lane = torch.arange(512, dtype=torch.float32)
    angle = torch.stack([-2 * math.pi * lane / (2 ** (stage+1)) for stage in range(10)])
    return real, imag, angle.cos(), angle.sin()


def nested_jagged_mean_pool():
    def offsets(n):
        sizes = torch.tensor([8, 24], dtype=torch.int32).repeat(n//2)
        return torch.cat((sizes.new_zeros(1), sizes.cumsum(0).int()))
    return offsets(256), offsets(4096), torch.randn(65536, 128)


def nested_jagged_mean_pool_identity():
    docs, sents, x = nested_jagged_mean_pool()
    return docs, sents, torch.arange(4096, dtype=torch.int32), torch.arange(65536, dtype=torch.int32), x


def nested_jagged_mean_pool_split():
    return nested_jagged_mean_pool()


def kmeans_assign():
    points = torch.randn((65536, 64), dtype=torch.float16) * 0.1
    centroids = torch.randn((64, 64), dtype=torch.float16) * 0.1
    return (points, centroids)


def sorted_nucleus_cutoff():
    ranks = torch.arange(4093, dtype=torch.float32)
    probabilities = torch.softmax(-ranks / 256.0, dim=0)[None, :].expand(1024, -1).contiguous()
    return (probabilities, 0.9)


def insertion_top_k():
    logits = torch.randn((1024, 4093), dtype=torch.float32)
    return (logits,)


def viterbi():
    emissions = torch.randn((64, 256, 64), dtype=torch.float32) * 0.1
    transitions = torch.randn((64, 64), dtype=torch.float32) * 0.1
    return (emissions, transitions)


def smith_waterman():
    query = torch.randint(0, 20, (128, 128), dtype=torch.int32)
    reference = torch.randint(0, 20, (128, 128), dtype=torch.int32)
    return (query, reference)


def bitonic_sort():
    values = torch.randn((4096, 256), dtype=torch.float32)
    return (values,)


def mla_head_query_projection():
    source = torch.randn((1, 512, 8, 128), dtype=torch.float16) * 0.1
    weight = torch.randn((8, 512, 128), dtype=torch.float16) * 0.05
    return (source, weight)


def mla_head_value_projection():
    source = torch.randn((1, 512, 8, 512), dtype=torch.float16) * 0.1
    weight = torch.randn((8, 128, 512), dtype=torch.float16) * 0.05
    return (source, weight)


def csr_spmm():
    rows = columns = 8192
    nonzeros_per_row = 32
    features = 128
    nonzeros = rows * nonzeros_per_row
    row_offsets = torch.arange(rows + 1, dtype=torch.int32) * nonzeros_per_row
    column_indices = torch.randint(0, columns, (nonzeros,), dtype=torch.int32)
    values = torch.randn((nonzeros,), dtype=torch.float32) * 0.1
    dense = torch.randn((columns, features), dtype=torch.float32)
    return (row_offsets, column_indices, values, dense)

"""Eager input definitions for row algebra, layout changes and tensor contractions."""

import math
import torch


def quantized_gemm():
    x = torch.randn(4096, 4096, dtype=torch.float16) / math.sqrt(4096)
    w = torch.randn(4096, 14336, dtype=torch.float16)
    bias = torch.randn(14336) * .25
    residual = torch.randn(4096, 14336, dtype=torch.float16) * .25
    return x, w, bias, residual, torch.linspace(1./48, 1./24, 14336)


def weight_only_int4():
    x = torch.randn(512, 2048, dtype=torch.float16) * .05
    codes = torch.randint(-8, 8, (2048, 4096), dtype=torch.int32)
    words = sum((codes[i::8] & 15) << (4*i) for i in range(8))
    scales = .01 + .02 * torch.rand(32, 4096, dtype=torch.float16)
    return x, words, scales


def w4a8_gemm():
    return (torch.randint(-128, 128, (4096, 4096), dtype=torch.int8),
            torch.randint(0, 256, (14336, 2048), dtype=torch.uint8))


def bitnet_int2_decode():
    x = torch.randint(-8, 8, (1, 4096), dtype=torch.int8)
    binary = torch.randint(0, 2, (4096, 4096), dtype=torch.int8).view(4096, 256, 4, 4)
    packed = sum(binary[:, :, i].byte() << (2*i) for i in range(4))
    return x, packed.flatten(1)


def max_pool2d():
    return (torch.randn((8, 32, 128, 128), dtype=torch.float16),)


def flaggems_max_pool2d_with_indices():
    return (torch.randn((8, 32, 128, 128), dtype=torch.float16),)


def rotary_embedding_flat():
    x = torch.randn((65536, 128), dtype=torch.float16)
    cos = torch.randn((2048, 64), dtype=x.dtype)
    return x, cos, torch.randn_like(cos)


def rotary_embedding_equivalent_index():
    return rotary_embedding_flat()


def rotary_embedding_bf16():
    x = torch.randn((4, 4096, 32, 128), dtype=torch.bfloat16)
    inv = 1.0 / 10000 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128)
    angle = torch.outer(torch.arange(4096, dtype=torch.float32), inv)
    return x, angle.cos(), angle.sin()


def alternating_signed_indices():
    shape_source = torch.empty((4093, 8191), dtype=torch.float32)
    return (shape_source,)


def boolean_reduction():
    shape_source = torch.empty((8192, 4093), dtype=torch.float32)
    return (shape_source,)


def _mix_dropout_seed(seed: int):
    mixed = int(seed) * 2654435761 & 4294967295
    if mixed >= 2147483648:
        mixed -= 4294967296
    return mixed


def dropout():
    x = torch.randn((8192, 4096), dtype=torch.float16)
    probability = 0.1
    mixed_seed = _mix_dropout_seed(12345)
    inverse_keep = 1.0 / (1.0 - probability)
    return (x, mixed_seed, probability, inverse_keep)


def flaggems_addcmul():
    shape = (64, 128, 4096)
    x = torch.randn(shape, dtype=torch.bfloat16)
    scale = torch.randn(shape[:2], dtype=torch.bfloat16)
    bias = torch.randn(shape[:2], dtype=torch.bfloat16)
    return (x, scale, bias)


def flaggems_logsumexp():
    x = torch.randn((8192, 8192), dtype=torch.float32)
    return (x,)


def flaggems_softmax_backward():
    probabilities = torch.randn((4096, 4097), dtype=torch.float32)
    upstream = torch.randn_like(probabilities)
    return (probabilities, upstream)


def flaggems_transpose_copy():
    x = torch.randn((4093, 8191), dtype=torch.float16)
    return (x,)


def fused_add_rms_norm():
    shape = (8192, 4096)
    x = torch.randn(shape, dtype=torch.bfloat16) * 0.5
    residual = torch.randn_like(x) * 0.5
    weight = torch.randn((4096,), dtype=torch.bfloat16)
    return (x, residual, weight, 0.000244140625, 1e-06, 1.0)


def gelu():
    x = torch.randn((8192, 4096), dtype=torch.float16)
    return (x,)


def grouped_query_head_add():
    query = torch.randn((32, 4096), dtype=torch.float16)
    key = torch.randn((8, 4096), dtype=torch.float16)
    return (query, key)


def integer_log2_floor():
    values = torch.randint(1, 1073741824, (262144,), dtype=torch.int32)
    return (values,)


def matrix_transpose_product_domains():
    x = torch.randn((4093, 8191), dtype=torch.float16)
    return (x,)


def matrix_transpose_scalar_domains():
    x = torch.randn((4093, 8191), dtype=torch.float16)
    return (x,)


def paired_sum_product():
    x = torch.randn((1048576,), dtype=torch.float32)
    y = torch.randn_like(x)
    return (x, y)


def rms_norm_bf16():
    x = torch.randn((8192, 4096), dtype=torch.bfloat16)
    weight = torch.randn((4096,), dtype=torch.bfloat16)
    return (x, weight, 0.000244140625, 1e-06)


def rms_norm_f32():
    x = torch.randn((8192, 4096), dtype=torch.float32)
    return (x, 0.000244140625, 1e-05)


def shifted_row_copy():
    x = torch.randn((4096, 1024), dtype=torch.float32)
    return (x,)


def roll_rows_forward():
    x = torch.randn((8192, 4096), dtype=torch.float16).reshape(-1)
    return (x,)


def swiglu_backward():
    shape = (4096, 4096)
    dc = torch.randn(shape, dtype=torch.bfloat16) * 0.5
    a = torch.randn(shape, dtype=torch.bfloat16) * 0.5
    b = torch.randn(shape, dtype=torch.bfloat16) * 0.5
    return (dc, a, b)


def swiglu_forward_helper():
    shape = (4096, 14336)
    gate = torch.randn(shape, dtype=torch.bfloat16) * 0.5
    up = torch.randn_like(gate) * 0.5
    return (gate, up)


def weighted_layer_norm_second_moment():
    x = torch.randn((8192, 4096), dtype=torch.float32)
    weight = torch.randn((4096,), dtype=torch.float32)
    bias = torch.randn_like(weight)
    return (x, weight, bias, 0.000244140625, 1e-05)


def batched_gemm_nt():
    logical_a = torch.randn((32, 512, 1024), dtype=torch.bfloat16)
    logical_a /= math.sqrt(1024)
    logical_b = torch.randn((32, 1024, 512), dtype=torch.bfloat16)
    b = logical_b.transpose(-1, -2).contiguous()
    return (logical_a, b)


def batched_gemm_tn():
    logical_a = torch.randn((32, 512, 1024), dtype=torch.bfloat16)
    logical_a /= math.sqrt(1024)
    logical_b = torch.randn((32, 1024, 512), dtype=torch.bfloat16)
    a = logical_a.transpose(-1, -2).contiguous()
    return (a, logical_b)


def batched_gemm_tt():
    logical_a = torch.randn((32, 512, 1024), dtype=torch.bfloat16)
    logical_a /= math.sqrt(1024)
    logical_b = torch.randn((32, 1024, 512), dtype=torch.bfloat16)
    a = logical_a.transpose(-1, -2).contiguous()
    b = logical_b.transpose(-1, -2).contiguous()
    return (a, b)


def matrix_vector():
    matrix = torch.randn((1024, 1024), dtype=torch.float32)
    vector = torch.randn((1024,), dtype=torch.float32)
    return (matrix, vector)


def vector_matrix():
    vector = torch.randn((1024,), dtype=torch.float32)
    matrix = torch.randn((1024, 1024), dtype=torch.float32)
    return (vector, matrix)


def vector_outer():
    lhs = torch.randn((1024,), dtype=torch.float32)
    rhs = torch.randn_like(lhs)
    return (lhs, rhs)


def vector_dot():
    lhs = torch.randn((1048576,), dtype=torch.float32)
    rhs = torch.randn_like(lhs)
    return (lhs, rhs)


def gated_dual_gemm():
    x = torch.randn((2048, 4096), dtype=torch.float16)
    x /= math.sqrt(4096)
    gate_weight = torch.randn((4096, 4096), dtype=torch.float16)
    value_weight = torch.randn_like(gate_weight)
    return (x, gate_weight, value_weight)


def qkv_projection():
    tokens = hidden = projection = 4096
    x = torch.randn((tokens, hidden), dtype=torch.float16)
    weights = tuple((torch.randn((hidden, projection), dtype=torch.float16) for _ in range(3)))
    packed_weights = torch.stack(weights)
    return (x, packed_weights)


def gemm_loop_interchange():
    a = torch.randn((4096, 4096), dtype=torch.float16) * 0.1
    b = torch.randn((4096, 14336), dtype=torch.float16) * 0.1
    return (a, b)


def stable_softmax_online():
    x = torch.randn((8192, 8192), dtype=torch.float32)
    return (x,)


def streamed_online_softmax():
    x = torch.randn((8192, 8192), dtype=torch.float32)
    return (x,)


def streamed_online_softmax_f16():
    x = torch.randn((8192, 8192), dtype=torch.float16)
    return (x,)


def streamed_online_softmax_inline():
    x = torch.randn((8192, 8192), dtype=torch.float32)
    return (x,)


def embedding_lookup_f32():
    table = torch.randn((8192, 1021), dtype=torch.float32)
    indices = torch.randint(0, 8192, (8192,), dtype=torch.int32)
    return (table, indices)


def index_select():
    source = torch.randn((65536, 4096), dtype=torch.float16)
    indices = torch.arange(0, 65536, 2, dtype=torch.int64)
    return (source, indices)


def scalar_table_lookup():
    labels = torch.randint(0, 65536, (65536,), dtype=torch.int32)
    table = torch.randn((65536, 128), dtype=torch.float32)
    return (labels, table)


def silu_and_mul_packed():
    packed = torch.randn((4096, 28672), dtype=torch.bfloat16)
    return (packed,)

"""State transitions, contractions and spatial windows on the CPU."""

import math
import torch


def mamba_chunk_state():
    (batch, sequence, heads, groups, dimension, state, chunk) = (1, 2048, 32, 8, 64, 128, 256)
    chunks = sequence // chunk
    state_basis = torch.randn((batch, sequence, groups, state), dtype=torch.float16)
    x = torch.randn((batch, sequence, heads, dimension), dtype=torch.float16)
    dt = torch.randn((batch, heads, chunks, chunk), dtype=torch.float16)
    cumulative_decay = torch.cumsum(-torch.rand_like(dt) * 0.1, dim=-1)
    return (state_basis, x, dt, cumulative_decay)


def mamba_chunk_state_bf16():
    x = torch.randn((1, 2048, 32, 64), dtype=torch.bfloat16)
    basis = torch.randn((1, 2048, 8, 128), dtype=torch.bfloat16)
    dt = torch.rand((1, 32, 8, 256), dtype=torch.float32) * 0.01
    decay = -torch.rand_like(dt).cumsum(-1) * 0.01
    return (basis, x, dt, decay)


def mamba_chunk_scan():
    (batch, sequence, heads, groups, dimension, state, chunk) = (1, 2048, 32, 8, 64, 128, 256)
    chunks = sequence // chunk
    cb = torch.randn((batch, chunks, groups, chunk, chunk), dtype=torch.float16) * 0.05
    x = torch.randn((batch, sequence, heads, dimension), dtype=torch.float16) * 0.1
    dt = torch.rand((batch, heads, chunks, chunk), dtype=torch.float16) * 0.1
    dA = -torch.rand_like(dt) * 0.1
    state_matrix = torch.randn((batch, sequence, groups, state), dtype=torch.float16) * 0.05
    previous = torch.randn((batch, chunks, heads, dimension, state), dtype=torch.float16) * 0.05
    residual_scale = torch.randn((heads,), dtype=torch.float16) * 0.1
    return (cb, x, dt, dA, state_matrix, previous, residual_scale)


def mamba_chunk_scan_bf16():
    x = torch.randn((1, 2048, 32, 64), dtype=torch.bfloat16)
    state_matrix = torch.randn((1, 2048, 8, 128), dtype=torch.bfloat16)
    cb = torch.randn((1, 8, 8, 256, 256), dtype=torch.bfloat16) * 0.01
    dt = torch.rand((1, 32, 8, 256), dtype=torch.float32) * 0.01
    decay = -torch.rand_like(dt).cumsum(-1) * 0.01
    previous = torch.randn((1, 8, 32, 64, 128), dtype=torch.float32) * 0.01
    residual = torch.randn((32,), dtype=torch.float32) * 0.01
    return (cb, x, dt, decay, state_matrix, previous, residual)


def mamba_state_passing():
    states = torch.randn((1, 8, 32, 8192), dtype=torch.float32) * 0.01
    decay = -torch.rand((1, 32, 8), dtype=torch.float32) * 0.1
    initial = torch.zeros((1, 32, 8192), dtype=torch.float32)
    return (states, decay, initial)


def recurrent_gated_delta_fwd():
    (batch, sequence, heads, key_dimension, value_dimension) = (2, 2048, 8, 128, 128)
    query = torch.randn((batch, sequence, heads, key_dimension), dtype=torch.bfloat16) * 0.1
    key = torch.randn_like(query) * 0.1
    value = torch.randn((batch, sequence, heads, value_dimension), dtype=torch.bfloat16) * 0.1
    gate = -torch.rand((batch, sequence, heads), dtype=torch.bfloat16) * 0.5
    beta = torch.sigmoid(torch.randn_like(gate))
    scale = 1.0 / math.sqrt(key_dimension)
    return (query, key, value, gate, beta, scale)


def jagged_mean():
    lengths = torch.arange(512, dtype=torch.int32) % 128 + 1
    offsets = torch.empty(513, dtype=torch.int32)
    offsets[0] = 0
    offsets[1:] = torch.cumsum(lengths, dim=0)
    values = torch.randn((33024, 128), dtype=torch.float32)
    return (values, offsets)


def selective_state_scan():
    x = torch.randn((128, 4096), dtype=torch.float32) * 0.05
    decay = 0.9 + 0.09 * torch.rand_like(x)
    drive = torch.randn_like(x) * 0.05
    return (x, decay, drive)


def csr_spmv():
    rows = columns = 32768
    nonzeros_per_row = 32
    nonzeros = rows * nonzeros_per_row
    row_offsets = torch.arange(rows + 1, dtype=torch.int32) * nonzeros_per_row
    column_indices = torch.randint(0, columns, (nonzeros,), dtype=torch.int32)
    values = torch.randn((nonzeros,), dtype=torch.float32) * 0.1
    vector = torch.randn((columns,), dtype=torch.float32)
    return (row_offsets, column_indices, values, vector)


def ragged_grouped_gemm():
    x = torch.randn((8192, 4096), dtype=torch.float16)
    x /= math.sqrt(4096)
    offsets = torch.tensor([0, 256, 512, 1024, 2048, 4096, 6144, 7168, 8192], dtype=torch.int32)
    weight = torch.randn((8, 4096, 4096), dtype=torch.float16)
    return (x, offsets, weight)


def ragged_grouped_gemm_bf16():
    rows = (256, 512, 1024, 2048)
    x = torch.cat(tuple((torch.randn((count, 4096), dtype=torch.bfloat16) for count in rows)))
    weight = torch.stack(tuple((torch.randn((4096, 4096), dtype=torch.bfloat16) for _ in rows)))
    offsets = torch.tensor((0, 256, 768, 1792, 3840), dtype=torch.int32)
    return (x, offsets, weight)


def causal_conv1d():
    x = torch.randn((8, 2048, 4096), dtype=torch.float16) * 0.1
    weight = torch.randn((2048, 4), dtype=torch.float16) * 0.1
    bias = torch.randn((2048,), dtype=torch.float16) * 0.1
    return (x, weight, bias)


def causal_conv1d_bf16():
    x = torch.randn((4, 4096, 4096), dtype=torch.bfloat16).transpose(1, 2)
    weight = torch.randn((4096, 4), dtype=torch.bfloat16)
    bias = torch.randn((4096,), dtype=torch.bfloat16)
    return (x, weight, bias)


def flaggems_conv1d():
    x = torch.randn((64, 16384), dtype=torch.float16)
    weight = torch.randn((5,), dtype=torch.float16)
    return (x, weight)


def compact_nonzero():
    values = torch.randn((64, 4096), dtype=torch.float32)
    values[torch.rand_like(values) < 0.7] = 0.0
    return (values,)


def ordered_prefix():
    x = torch.randn((512, 17, 31), dtype=torch.float32) * 0.01
    return (x,)


def ordered_prefix_nested():
    x = torch.randn((512, 17, 31), dtype=torch.float32) * 0.1
    return (x,)


def flash_attention_f16():
    q = torch.randn((4, 32, 4096, 128), dtype=torch.float16)
    (k, v) = (torch.randn_like(q), torch.randn_like(q))
    return (q, k, v, 128 ** (-0.5))


def flash_gqa_attention_f16():
    q = torch.randn((4, 32, 4096, 128), dtype=torch.float16)
    k = torch.randn((4, 8, 4096, 128), dtype=torch.float16)
    v = torch.randn_like(k)
    return (q, k, v, 128 ** (-0.5))


def flash_attention_bf16():
    dimension = 128
    q = torch.randn((2, 32, 4096, dimension), dtype=torch.bfloat16)
    k = torch.randn((2, 8, 4096, dimension), dtype=torch.bfloat16)
    v = torch.randn_like(k)
    return (q, k, v, dimension ** (-0.5))


def conv2d():
    x = torch.randn((16, 256, 256), dtype=torch.float16) * 0.1
    weight = torch.randn((3, 3), dtype=torch.float16) * 0.1
    return (x, weight)


def conv2d_reduce_order():
    x = torch.randn((16, 256, 256), dtype=torch.float16) * 0.1
    weight = torch.randn((3, 3), dtype=torch.float16) * 0.1
    return (x, weight)


def chunk_gated_delta():
    query = torch.randn((2, 2048, 8, 128), dtype=torch.bfloat16) * 0.1
    key = torch.randn_like(query) * 0.1
    value = torch.randn_like(query) * 0.1
    gate = -torch.rand((2, 2048, 8), dtype=torch.bfloat16) * 0.5
    beta = torch.sigmoid(torch.randn_like(gate))
    return query, key, value, gate, beta, 128 ** -0.5

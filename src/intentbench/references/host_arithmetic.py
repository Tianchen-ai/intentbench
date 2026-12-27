"""Eager references with the original visible rounding points."""

import torch
from torch.nn import functional as F

def dropout(x, mixed_seed, drop_probability, inverse_keep_probability):
    offsets = torch.arange(x.numel(), dtype=torch.int32).reshape(x.shape)
    hashed = offsets * 1103515245 + mixed_seed
    hashed = hashed ^ hashed >> 16
    hashed = hashed ^ hashed << 8
    hashed = hashed ^ hashed >> 4
    random = (hashed & 2147483647).float() / 2147483647.0
    scaled = x * torch.tensor(inverse_keep_probability, dtype=x.dtype)
    return torch.where(random > drop_probability, scaled, 0.0)

def fused_add_rms_norm(x, residual, weight, inverse_features, epsilon, weight_offset):
    summed = (x.float() + residual.float()).to(x.dtype)
    summed_f32 = summed.float()
    inverse_rms = torch.rsqrt(summed_f32.square().sum(dim=1, keepdim=True) * inverse_features + epsilon)
    normalized = (summed_f32 * inverse_rms * (weight.float() + weight_offset)).to(x.dtype)
    return (normalized, summed)


def compact_nonzero(values):
    flags = values != 0.0
    prefix = flags.to(torch.int32).cumsum(dim=1, dtype=torch.int32)
    output = torch.full_like(prefix, -1)
    rows, columns = torch.nonzero(flags, as_tuple=True)
    output[rows, prefix[rows, columns].long() - 1] = columns.to(torch.int32)
    return output, flags.sum(dim=1, dtype=torch.int32)


def flash_attention_bf16_fwd(query, key, value, scale, *, causal=True):
    group = query.shape[1] // key.shape[1]
    keys = key.repeat_interleave(group, dim=1).float()
    values = value.repeat_interleave(group, dim=1).float()
    return F.scaled_dot_product_attention(query.float(), keys, values, is_causal=causal, scale=scale).to(query.dtype)


def recurrent_gated_delta_fwd(query, key, value, gate, beta, scale):
    batch, sequence, heads, dimension = query.shape
    state = torch.zeros((batch, heads, dimension, value.shape[-1]), dtype=torch.float32)
    output = torch.empty_like(value)
    for position in range(sequence):
        q = query[:, position].float() * scale
        k = key[:, position].float()
        v = value[:, position].float()
        decayed = state * gate[:, position].float().exp()[..., None, None]
        remembered = (decayed * k[..., None]).sum(dim=-2)
        update = (v - remembered) * beta[:, position].float()[..., None]
        state = decayed + k[..., None] * update[..., None, :]
        output[:, position] = (state * q[..., None]).sum(dim=-2).to(value.dtype)
    return output, state


def selective_state_scan(x, decay, drive):
    state = torch.zeros((x.shape[0],), dtype=x.dtype)
    output = torch.empty_like(x)
    for position in range(x.shape[1]):
        state = decay[:, position] * state + drive[:, position] * x[:, position]
        output[:, position] = state
    return output


def kmeans_assign(points, centroids):
    distances = (points.float().square().sum(dim=1, keepdim=True)
                 + centroids.float().square().sum(dim=1)[None, :]
                 - 2.0 * points.float() @ centroids.float().T)
    minimum, assignment = distances.min(dim=1)
    return assignment.to(torch.int32), minimum

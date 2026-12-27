"""Numerical fields of the Q8_K activation record."""
import numpy as np


def q8_fields(blocks, *, tie_break="first"):
    rows = blocks.reshape(-1, 256)
    if tie_break == "first":
        extreme = rows[np.arange(len(rows)), np.abs(rows).argmax(axis=1)]
    elif tie_break == "negative":
        # The vector implementation of GGML selects the smaller endpoint
        # on a tie. Every byte, including the signed scale, remains visible.
        hi, lo = rows.max(axis=1), rows.min(axis=1)
        extreme = np.where(np.abs(hi) > np.abs(lo), hi, lo)
    else:
        raise ValueError("unrecognized Q8_K tie rule")
    inverse = np.divide(np.float32(-127), extreme, out=np.zeros_like(extreme),
                        where=extreme != 0)
    scale = np.divide(np.float32(1), inverse, out=np.zeros_like(inverse),
                      where=inverse != 0)
    codes = np.clip(np.rint(rows * inverse[:, None]), -128, 127).astype(np.int8)
    return scale, codes


def q8_records(blocks, *, tie_break="first"):
    """Little-endian GGML records, including all sixteen sums of stored codes."""
    scale, codes = q8_fields(blocks, tie_break=tie_break)
    sums = codes.reshape(-1, 16, 16).sum(axis=2, dtype=np.int16)
    return np.concatenate((scale.astype("<f4").view(np.uint8).reshape(-1, 4),
                           codes.view(np.uint8), sums.astype("<i2").view(np.uint8)), axis=1)


def q4_values(records, dtype=np.float32):
    """Decode the two half scales, eight 6-bit pairs and 256 nibbles per block."""
    if records.dtype != np.uint8 or records.shape[-1] != 144:
        raise ValueError("expected Q4_K byte records")
    factors = records[..., :4].copy().view("<f2").astype(dtype)
    header = records[..., 4:16]
    low = header[..., :8] & 63
    high = ((header[..., :8] >> 6) << 4) | np.concatenate(
        (header[..., 8:] & 15, header[..., 8:] >> 4), axis=-1)
    scales = np.concatenate((low[..., :4], high[..., :4]), axis=-1)
    biases = np.concatenate((low[..., 4:], high[..., 4:]), axis=-1)
    payload = records[..., 16:].reshape(*records.shape[:-1], 4, 32)
    codes = np.stack((payload & 15, payload >> 4), axis=-2).reshape(*records.shape[:-1], 8, 32)
    values = ((factors[..., 0:1] * scales)[..., None] * codes
              - (factors[..., 1:2] * biases)[..., None])
    return values.reshape(*records.shape[:-1], 256)


def projection(records, activations, dtype=np.float64):
    """Independent dense arithmetic on both decoded operands, including Q8_K rounding."""
    m, groups, width = activations.shape
    if width != 256 or records.shape[1:] != (groups, 144):
        raise ValueError("Q4_K and Q8_K reduction extents differ")
    # Deduplicate identical rows of a repeated fixture only in the oracle.
    # No computation or storage is removed from either timed implementation.
    weights = records
    if np.array_equal(records, np.broadcast_to(records[:1], records.shape)):
        weights = records[:1]
    scale, codes = q8_fields(activations.astype(np.float32, copy=False))
    x = (codes.astype(dtype) * scale.astype(dtype)[:, None]).reshape(m, -1)
    result = np.empty((m, len(weights)), dtype=dtype)
    for first in range(0, len(weights), 64):
        block = q4_values(weights[first:first + 64], dtype)
        result[:, first:first + len(block)] = x @ block.reshape(len(block), -1).T
    return np.broadcast_to(result, (m, len(records))).copy()

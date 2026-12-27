"""Quantized record reference routines and RVV execution checks."""
import numpy as np

from ..model import EnvironmentUnavailable


def check_execution(environment, requires_ime):
    if environment.threads != 1:
        raise EnvironmentUnavailable("the RVV cases specify a single CPU worker")
    if requires_ime:
        raise EnvironmentUnavailable(
            "the IME case requires a native RISC-V matrix extension on the selected CPU"
        )


def q4_projection_reference(weights, activation, *, fp64=False):
    from ..references.quantization import q8_fields

    scale, codes = q8_fields(activation.astype("float32", copy=False))
    return q4_q8_dot(weights, scale, codes, fp64=fp64 or activation.dtype == np.float64)


def q4_q8_dot(weights, scale, codes, *, fp64):
    n, g, _ = weights.shape
    d = weights[..., :2].copy().view("<f2").reshape(n, g).astype("float32")
    dmin = weights[..., 2:4].copy().view("<f2").reshape(n, g).astype("float32")
    packed = weights[..., 4:16].astype("int32")
    qs = weights[..., 16:]
    scales = np.empty((n, g, 8), dtype="float32")
    minimum = np.empty_like(scales)
    for j in range(8):
        if j < 4:
            scales[..., j] = packed[..., j] & 63
            minimum[..., j] = packed[..., j + 4] & 63
        else:
            scales[..., j] = (packed[..., j + 4] & 15) | ((packed[..., j - 4] >> 6) << 4)
            minimum[..., j] = (packed[..., j + 4] >> 4) | ((packed[..., j] >> 6) << 4)
    if fp64:
        dequant64 = np.empty((n, g, 256), dtype="float64")
        with np.errstate(invalid="ignore"):
            d64, dmin64 = d.astype("float64"), dmin.astype("float64")
        for j in range(8):
            values = ((qs[..., j // 2 * 32 : (j // 2 + 1) * 32] >> (4 * (j % 2))) & 15).astype("float64")
            dequant64[..., j * 32 : (j + 1) * 32] = (
                d64[..., None] * scales[..., j, None].astype("float64") * values
                - dmin64[..., None] * minimum[..., j, None].astype("float64")
            )
        quantized64 = codes.astype("float64") * scale[:, None].astype("float64")
        return np.einsum("ngk,gk->n", dequant64, quantized64, dtype="float64")
    dequant = np.empty((n, g, 256), dtype="float32")
    for j in range(8):
        values = (qs[..., j // 2 * 32 : (j // 2 + 1) * 32] >> (4 * (j % 2))) & 15
        dequant[..., j * 32 : (j + 1) * 32] = (
            d[..., None] * scales[..., j, None] * values - dmin[..., None] * minimum[..., j, None]
        )
    quantized = codes.astype("float32") * scale[:, None].astype("float32")
    return np.einsum("ngk,gk->n", dequant, quantized, dtype="float32")


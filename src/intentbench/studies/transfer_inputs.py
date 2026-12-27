"""Public inputs and independent references for structural transfer experiments."""
import numpy as np

# The equal shapes of the two feature tables in cross_residual are intentional.
# Extent equality alone must never license sharing products.
SIZES = {
    "filter_bank": ((2, 16, 1024, 32), (2, 7, 257, 17)),
    "image_features": ((2, 16, 32, 32, 32), (2, 7, 13, 19, 17)),
    "gram_residual": ((512, 128), (131, 67)),
    "cross_residual": ((512, 128), (131, 67)),
    "row_energy": ((512, 128, 512), (131, 67, 131)),
    "lu_factor": ((96,), (65,)),
    "column_pivots": ((256,), (65,)),
}
TIERS = ("regular", "tail")
SEED = 32657


def inputs(name, tier, seed=SEED):
    shape = SIZES[name][TIERS.index(tier)]
    rng = np.random.default_rng(seed)

    def tensor(*dims):
        # Identical FP32 operands on full and reduced-mantissa matrix units.
        # A finer, non-dyadic stream is used for elimination.
        return rng.integers(-32, 33, dims, dtype=np.int32).astype(np.float32) / 64

    if name == "filter_bank":
        b, c, t, f = shape
        return tensor(b, c, t), tensor(f, c, 5)
    if name == "image_features":
        b, c, h, w, f = shape
        return tensor(b, c, h, w), tensor(f, c, 3, 3), tensor(f)
    if name in ("gram_residual", "cross_residual"):
        m, k = shape
        x, y, target = tensor(m, k), tensor(m, k), tensor(m, m)
        target[np.tril_indices(m, -1)] += 1
        return (x, target) if name == "gram_residual" else (x, y, target)
    if name == "row_energy":
        m, k, n = shape
        return tensor(m, k), tensor(k, n)
    n, = shape
    if name == "lu_factor":
        x = rng.uniform(-1 / n, 1 / n, size=(n, n)).astype(np.float32)
        x[np.diag_indices(n)] += 2
        return (x,)
    x = tensor(n, n)
    x[1:3, 0] = -2  # tied winners, with different rows
    x[-2:, -2] = (0., -0.)  # equal in value but distinguishable by sign
    return (x,)


def oracle(name, values):
    """Compute in binary64. No DSL lowering or generated result is consulted."""
    x, *rest = [a.astype(np.float64) for a in values]
    if name in ("filter_bank", "image_features"):
        weight, *bias = rest
        radii = tuple(n // 2 for n in weight.shape[2:])
        data = np.pad(x, [(0, 0), (0, 0)] + [(r, r) for r in radii])
        positions = np.lib.stride_tricks.sliding_window_view(
            data, weight.shape[2:], axis=tuple(range(2, data.ndim)))
        # Sum each translated feature plane in input order.
        result = np.zeros((len(x), len(weight), *x.shape[2:]))
        for tap in np.ndindex(*weight.shape[2:]):
            patch = np.moveaxis(positions[(Ellipsis, *tap)], 1, -1)
            result += np.moveaxis(patch @ weight[(Ellipsis, *tap)].T, -1, 1)
        if bias:
            result += bias[0][None, :, None, None]
    elif name in ("gram_residual", "cross_residual"):
        other = x if name == "gram_residual" else rest[0]
        result = np.abs(x @ other.T - rest[-1]).sum(keepdims=True).reshape(1)
    elif name == "row_energy":
        result = np.square(x @ rest[0]).sum(axis=1)
    elif name == "lu_factor":
        result = x.copy()
        for i in range(len(x) - 1):
            result[i+1:, i] /= result[i, i]
            result[i+1:, i+1:] -= np.outer(result[i+1:, i], result[i, i+1:])
    elif name == "column_pivots":
        rows = np.array([k + x[k:, k].argmin() for k in range(len(x))], dtype=np.int64)
        return x[rows, np.arange(len(x))].astype(np.float32), rows
    else:
        raise ValueError(name)
    return (result.astype(np.float32),)


def validate(name, actual, expected):
    errors = []
    for output, reference in zip(actual, expected, strict=True):
        if output.dtype != reference.dtype or output.shape != reference.shape:
            raise ValueError(f"wrong output type or shape for {name}")
        if not np.isfinite(output).all():
            raise ValueError(f"non-finite output for {name}")
        if name == "column_pivots":
            np.testing.assert_array_equal(output, reference)
            if output.dtype.kind == "f":
                np.testing.assert_array_equal(np.signbit(output), np.signbit(reference))
        else:
            np.testing.assert_allclose(output, reference, rtol=2e-5, atol=2e-6)
        errors.append(float(np.max(np.abs(output - reference))))
    return errors

"""Deterministic token inputs and independent ordered state passing checks."""

from dataclasses import dataclass

import numpy as np


CHUNK = 128
LENGTHS = (8, 32)
CASES = ("aligned", "internal", "ordinary")
SEED = 2171


@dataclass(frozen=True)
class Tokens:
    initial: np.ndarray
    features: np.ndarray
    basis: np.ndarray
    decay: np.ndarray


def tokens(chunks, last=CHUNK, *, heads=32, width=64, rank=128):
    if chunks < 1 or not 0 < last <= CHUNK:
        raise ValueError("invalid chunk count or final length")
    n = CHUNK * (chunks - 1) + last
    rng = np.random.Generator(np.random.PCG64(SEED + chunks))
    return Tokens(
        rng.normal(0, 1 / 8, (heads, width, rank)),
        rng.normal(0, 1 / 8, (n, heads, width)),
        rng.normal(0, 1 / 8, (n, heads, rank)),
        rng.uniform(-1.25 / CHUNK, -.25 / CHUNK, (n, heads)),
    )


def identifiers(n, placement):
    if placement == "ordinary":
        cuts = []
    elif placement == "stress":
        # A boundary inside chunk zero, consecutive changes, and a cut at
        # the last valid position of the short final chunk.
        cuts = [1, 2, 5, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK, n - 1]
    elif placement in ("aligned", "internal"):
        shifts = (-17, 37, -63, 91) if placement == "internal" else (0,)
        cuts = [p + shifts[i % len(shifts)] for i, p in enumerate(range(2 * CHUNK, n, 2 * CHUNK))]
    else:
        raise ValueError(placement)
    if cuts and not (0 < cuts[0] and cuts[-1] < n and cuts == sorted(set(cuts))):
        raise ValueError("boundary pattern does not fit the input")
    return np.searchsorted(cuts, np.arange(n), side="right").astype(np.int32)[None, :]


def summarize(data, ids):
    """Construct the upstream update for the last active sequence only."""
    n, heads = data.decay.shape
    if ids.shape != (1, n):
        raise ValueError("expected a dense identifier for each token")
    updates, decay = [], []
    for begin in range(0, n, CHUNK):
        end = min(n, begin + CHUNK)
        # The interface carries the total decay even on a restart. Only
        # the upstream update excludes the preceding sequence's tokens.
        decay.append(data.decay[begin:end].sum(axis=0))
        first = max(begin, int(np.searchsorted(ids[0], ids[0, end - 1])))
        logs = data.decay[first:end]
        suffix = np.cumsum(logs[::-1], axis=0)[::-1] - logs
        weighted = data.features[first:end] * np.exp(suffix)[..., None]
        block = weighted.transpose(1, 2, 0) @ data.basis[first:end].transpose(1, 0, 2)
        updates.append(block.reshape(heads, -1))
    return (np.ascontiguousarray(np.stack(updates)[None], dtype=np.float32),
            np.ascontiguousarray(np.stack(decay, axis=1)[None], dtype=np.float32),
            np.ascontiguousarray(data.initial.reshape(1, heads, -1), dtype=np.float32), ids)


def oracle(args, *, ignore_ids=False):
    """Evaluate the FP32 interface in FP64 without a masked product."""
    updates, decay, initial, ids = args
    state = initial.astype(np.float64)
    incoming = np.empty_like(updates, dtype=np.float64)
    for i, begin in enumerate(range(0, ids.shape[1], CHUNK)):
        incoming[:, i] = state
        before = ids[0, begin - 1] if begin else 0
        if not ignore_ids and np.any(ids[0, begin:begin + CHUNK] != before):
            state = updates[:, i].astype(np.float64)
        else:
            state = state * np.exp(decay[:, :, i, None].astype(np.float64)) + updates[:, i]
    return incoming, state


def check_tokens(data, ids, expected):
    """Check three feature pairs on every head by stepping one token at a time."""
    _, width, rank = data.initial.shape
    x = np.array([0, width // 2, width - 1])
    y = np.array([rank - 1, rank // 2, 0])
    state = data.initial[:, x, y].copy()
    positions = x * rank + y
    previous = 0
    for t, current in enumerate(ids[0]):
        if t % CHUNK == 0:
            incoming = expected[0][0, t // CHUNK][:, positions]
            np.testing.assert_allclose(state, incoming, atol=1e-5, rtol=1e-5)
        if current != previous:
            state.fill(0.)
        state *= np.exp(data.decay[t, :, None])
        state += data.features[t][:, x] * data.basis[t][:, y]
        previous = current
    np.testing.assert_allclose(state, expected[1][0][:, positions], atol=1e-5, rtol=1e-5)
    return positions.tolist()


def perturb(args):
    """Negate only sequence zero's initial state and feature contributions."""
    updates, decay, initial, ids = args
    cut = int(np.flatnonzero(ids[0] != 0)[0]) // CHUNK
    # A chunk crossing the first boundary already excludes sequence zero.
    changed = updates.copy()
    changed[:, :cut] *= -1
    return (changed, decay, -initial, ids), cut

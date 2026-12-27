"""Independent checks for chunk boundaries, coverage and timing direction."""
from types import SimpleNamespace

import numpy as np
import pytest

from intentbench.model import Measurement
from intentbench.studies.packed_inputs import (
    CHUNK, check_tokens, identifiers, oracle, perturb, summarize, tokens,
)
from intentbench.studies.packed_state import max_change, timing, validate


@pytest.mark.parametrize("chunks", [8, 32])
def test_boundary_placements_keep_length_and_sequence_count(chunks):
    n = chunks * CHUNK
    aligned = identifiers(n, "aligned")[0]
    inside = identifiers(n, "internal")[0]
    assert inside.dtype == aligned.dtype == np.int32
    assert inside[0] == aligned[0] == 0
    assert inside[-1] == aligned[-1] == chunks // 2 - 1
    cuts = np.flatnonzero(np.diff(aligned)) + 1
    np.testing.assert_array_equal(cuts, np.arange(256, n, 256))
    moved = np.flatnonzero(np.diff(inside)) + 1
    np.testing.assert_array_equal(moved - cuts, np.resize([-17, 37, -63, 91], cuts.size))


@pytest.mark.parametrize("placement,last", [
    ("ordinary", CHUNK), ("aligned", CHUNK), ("internal", CHUNK), ("stress", 17),
])
def test_all_chunks_against_unbatched_token_recurrence(placement, last):
    data = tokens(8, last, heads=2, width=5, rank=7)
    ids = identifiers(len(data.decay), placement)
    args = summarize(data, ids)
    expected = oracle(args)
    assert len(check_tokens(data, ids, expected)) == 3
    passed, final = expected
    history = data.initial.copy()
    for t, seq in enumerate(ids[0]):
        if t % CHUNK == 0:
            incoming = passed[0, t // CHUNK].reshape(history.shape)
            np.testing.assert_allclose(history, incoming, atol=1e-6, rtol=0.)
        if t and seq != ids[0, t - 1]:
            history.fill(0.)
        for h in range(2):
            history[h] *= np.exp(data.decay[t, h])
            history[h] += np.outer(data.features[t, h], data.basis[t, h])
    np.testing.assert_allclose(final.reshape(history.shape), history, atol=1e-6, rtol=0.)
    if placement == "ordinary":
        np.testing.assert_array_equal(final, oracle(args, ignore_ids=True)[1])
    else:
        changed, k = perturb(args)
        assert max_change(expected, oracle(changed), k) == 0.
        assert max_change(oracle(args, ignore_ids=True), oracle(changed, ignore_ids=True), k) > 1e-4


def test_short_chunk_cannot_read_the_padding_or_drop_the_last_restart():
    data = tokens(4, 17, heads=1, width=3, rank=3)
    ids = identifiers(len(data.decay), "stress")
    updates, decay, initial, _ = summarize(data, ids)
    expected = oracle((updates, decay, initial, ids))
    outer = np.outer(data.features[-1, 0], data.basis[-1, 0])
    np.testing.assert_allclose(expected[1].reshape(3, 3), outer, atol=1e-7, rtol=0.)
    actual = tuple(a.astype(np.float32) for a in expected)
    validate(actual, expected)
    actual[0][0, -1, 0, 1] += 1e-2
    with pytest.raises(AssertionError):
        validate(actual, expected)
    actual[0].fill(np.nan)
    with pytest.raises(ValueError, match="missing"):
        validate(actual, expected)


def test_paired_state_overhead_is_the_inverse_direction_of_a_speedup():
    a = [{"median_ms": x} for x in (2, 3, 4)]
    b = [{"median_ms": x} for x in (4, 6, 5)]
    calls = [SimpleNamespace(metadata={"contention": {}}) for _ in range(2)]

    def result(kind):
        return timing([a, b], calls, Measurement(), 3_000_000, kind)

    assert result("native")["reference_over_generated"] == 2.
    assert result("ordinary")["packed_over_ordinary"] == .5
    assert result("aligned")["useful_gbs"] == 1.
    assert "reference_over_generated" not in result("internal")
    calls[0].metadata["contention"] = {"warn": True, "occupancy_warn": True}
    assert not result("native")["clean"]
    assert result("native")["reference_over_generated"] is None

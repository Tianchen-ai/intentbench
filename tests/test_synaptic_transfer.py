"""Order, all outputs and independent paired measurements for state transfer."""

from copy import deepcopy
import shutil

import numpy as np
import pytest

from intentbench.references.synaptic import CPU_CHOICES, variants
from intentbench.studies.synaptic import checked, results
from intentbench.studies.synaptic_inputs import check_snntorch, inputs, oracle, validate


def test_strict_threshold_and_delayed_reset():
    values = inputs("threshold")
    events, current, voltage = oracle(values)
    np.testing.assert_array_equal(events[0, 0, :3], [0., 0., 1.])
    assert np.count_nonzero(events != oracle(values, premature=True)[0]) > 0
    left, right = np.split(values[0], [3], axis=1)
    early, s, u = oracle((left, *values[1:]))
    late, *last = oracle((right, s, u))
    assert validate((np.concatenate((early, late), axis=1), *last),
                    (events, current, voltage)) == [0., 0., 0.]


@pytest.mark.parametrize("field", [0, 1, 2])
def test_a_wrong_event_or_missing_state_fails(field):
    gold = oracle(inputs("threshold"))
    got = deepcopy(gold)
    got[field].flat[0] += .5
    with pytest.raises(AssertionError):
        validate(got, gold)
    with pytest.raises(ValueError, match="both final"):
        validate(got[:-1], gold)


def test_public_module_agrees_at_reset_boundaries():
    pytest.importorskip("snntorch")
    values = inputs("threshold")
    assert check_snntorch(values, oracle(values)) == [0., 0., 0.]


def test_native_control_does_not_assume_strided_inputs_are_dense():
    x, s, u = inputs("threshold")
    with pytest.raises(ValueError, match="contiguous"):
        list(variants((x[:, :, ::-1], s, u), "cpu"))
    with pytest.raises(ValueError, match="initial states"):
        list(variants((x, s[:, :-1], u), "cpu"))


def test_fused_cpu_controls_match_all_outputs():
    if not shutil.which("c++"):
        pytest.skip("native comparison requires C++ and OpenMP")
    values = inputs("threshold")
    expected = oracle(values)
    widths = []
    for config, call in variants(values, "cpu"):
        try:
            detail = {}
            checked(call, expected, detail)
            assert detail["max_abs_error"] == [0., 0., 0.]
            widths.append(config["block"])
        finally:
            if call.close:
                call.close()
    assert tuple(widths) == CPU_CHOICES


def sample_record():
    def run(arms):
        return dict(clean=True, rounds=[
            [dict(round=i, position=(j+i) % len(arms), median_ms=t, samples_ms=[t]*7)
             for i, t in enumerate(times)] for j, times in enumerate(arms)])
    return dict(target="mojo", references=[{} for _ in range(6)], winner=1,
                selection=run([[t]*3 for t in [6., 1., 5., 2., 3., 4.]]),
                comparison=run([[1., 1., 1., 2., 2., 2.], [1., 2., 3., 4., 8., 10.]]))


def test_paired_ratios_use_only_fresh_rounds():
    row = results(sample_record())
    assert row["generated_ms"] == 1.5 and row["control_ms"] == 3.5
    assert row["reference_over_generated"] == 2.5


@pytest.mark.parametrize("fault", ["contended", "missing", "wrong", "zero", "repeated"])
def test_incomplete_or_unpaired_comparisons_are_not_summary_rows(fault):
    data = sample_record()
    turn = data["comparison"]["rounds"][0]
    if fault == "contended":
        data["selection"]["clean"] = False
    elif fault == "missing":
        turn.pop()
    elif fault == "wrong":
        data["winner"] = 2
    elif fault == "zero":
        turn[0]["samples_ms"][0] = 0.
    else:
        turn[0]["position"] = 1
    with pytest.raises(ValueError):
        results(data)

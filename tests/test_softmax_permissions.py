"""Offline checks for the finite-input GPU arithmetic comparison."""

import pytest

from intentbench.studies.softmax_permissions import POLICIES, summarize


def samples():
    arms = [{"name": name, "fast_math": fast, "denormal_fp_math": denormal,
             "grid": [8192, 1, 1], "launch": {"num_warps": 8, "num_stages": 2}}
            for name, fast, denormal in POLICIES]
    rows = [{"name": "tutorial"}, *arms]
    for i, row in enumerate(rows, 1):
        row.update(contended=False, rounds=[{"median_ms": t * i} for t in (1, 23, 3)])
    return rows


def test_one_launch_and_two_distinct_denominators():
    rows = samples()
    result = summarize(rows[::-1])
    assert result["fast_ieee"] == {"ms": 12, "ordinary_over_policy": .5, "tutorial_over_policy": .25}
    assert result["ordinary"]["ordinary_over_policy"] == 1
    rows[1]["contended"] = True
    assert summarize(rows) == {"status": "contention"}


@pytest.mark.parametrize("field,value", [
    ("grid", [4096, 1, 1]), ("launch", {"num_warps": 4}),
    ("denormal_fp_math", "ieee"), ("fast_math", False), ("name", "ordinary"),
])
def test_renamed_policy_or_new_work_mapping_cannot_enter_the_comparison(field, value):
    rows = samples()
    rows[-1][field] = value
    with pytest.raises(ValueError):
        summarize(rows)

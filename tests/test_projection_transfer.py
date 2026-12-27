"""Projection checks, schedule work and paired timing semantics."""
import json

import numpy as np
import pytest

from intentbench.studies.transfer import product_work, summarize
from intentbench.studies.transfer_inputs import SIZES, TIERS, inputs, oracle, validate
from intentbench.studies.transfer_report import write_csv


@pytest.mark.parametrize("name", SIZES)
@pytest.mark.parametrize("tier", TIERS)
def test_inputs_and_reference_are_comparable(name, tier):
    arrays = inputs(name, tier)
    answer = oracle(name, arrays)
    assert all(x.dtype == np.float32 for x in arrays)
    assert validate(name, answer, answer) == [0.] * len(answer)
    if name == "column_pivots":
        assert answer[1][0] == 1
        signed = answer[0].copy()
        assert signed[-2] == 0. and not np.signbit(signed[-2])
        signed[-2] = -0.
        with pytest.raises(AssertionError):
            validate(name, (signed, answer[1]), answer)
    elif name == "lu_factor":
        lu, = answer
        lower = np.tril(lu, -1).astype(np.float64) + np.eye(len(lu))
        np.testing.assert_allclose(lower @ np.triu(lu), arrays[0], atol=1e-6)
    elif name == "gram_residual":
        assert not np.array_equal(arrays[1], arrays[1].T)
    elif name == "cross_residual":
        assert not np.array_equal(arrays[0], arrays[1])


def test_reflected_panel_work_counts_complete_diagonal_groups():
    cpu = "cpu.reduced_panel = array<i64: 32, 64, 128>"
    assert product_work(cpu, "mojo", 512, 128)["products"] == 128
    assert product_work(cpu + " cpu.symmetric_product", "mojo", 512, 128)["products"] == 72
    dsa = '"dsa.panel_contract" columns = 64 : i64, rows = 32 : i64, depth = 96 : i64'
    assert product_work(dsa, "bangc", 131, 67)["products"] == 15
    assert product_work(dsa + " dsa.symmetric_product", "bangc", 131, 67)["products"] == 10


def _pair():
    def series(i, samples):
        return [dict(round=j, position=(j+i) % 2, samples_ms=[v]*7, median_ms=v)
                for j, v in enumerate(samples)]

    return dict(target="mojo", program="gram_residual", tier="regular", shapes=[[512, 128]],
                dtype="f32", policy="model", seed=32657, generated_errors=[0.],
                products=72, full_grid=dict(products=128, errors=[0.]),
                reuse=dict(clean=True, contention=[{}, {}], rounds=[
                    series(0, [2., 2., 4., 4., 8., 8.]), series(1, [2., 2., 8., 8., 8., 8.])]))


def test_summary_pairs_rounds_and_treats_drift_and_interference_separately():
    run = _pair()
    assert summarize(run, "reuse")["reference_over_generated"] == 1.
    report = run["reuse"]["contention"][1]
    report.update(warn=True, dispersion_warn=True, occupancy_warn=False)
    assert summarize(run, "reuse")["state"] == "paired"
    report["occupancy_warn"] = True
    assert summarize(run, "reuse") == {"state": "contended"}
    report.clear()
    run["reuse"]["rounds"][0][0]["median_ms"] = 5.
    with pytest.raises(ValueError, match="observations"):
        summarize(run, "reuse")


def test_recompute_from_saved_samples(tmp_path):
    (tmp_path / "environment.json").write_text(json.dumps(dict(target="mojo")))
    record = tmp_path / "gram_residual-regular.json"
    record.write_text(json.dumps(_pair()))
    row, = write_csv([tmp_path], tmp_path / "comparison.csv")
    assert row["reference"] == "full_grid" and row["reference_over_generated"] == 1.
    with pytest.raises(ValueError, match="duplicate run"):
        write_csv([tmp_path, tmp_path], tmp_path / "doubled.csv")
    changed = _pair()
    changed["producer_launch"] = {"num_warps": 2}
    changed["full_grid"]["producer_launch"] = {"num_warps": 4}
    record.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="unmatched schedule"):
        write_csv([tmp_path], tmp_path / "different.csv")

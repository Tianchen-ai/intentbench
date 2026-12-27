"""Negative observations require a numerical witness, including unaffected outputs."""
from dataclasses import asdict

from intentbench.harness.numerics import evaluate_outputs
from intentbench.studies.matrix import detected_control
from intentbench.studies.revision import correctness, counterexample
from intentbench.workloads.order import build


def test_controls_have_the_predicted_counterexamples():
    for trial in correctness():
        if trial.target != "mojo" or not trial.witness:
            continue
        workload = build(trial.name)
        case = next(c for c in workload.cases if c.name == trial.case)
        data = workload.inputs(case, trial.seed)
        expected = workload.oracle(case, data)
        high = workload.fp64_oracle(case, data)
        n, *coords = trial.witness
        actual = tuple(x.copy() for x in expected) if n > 1 else expected.copy()
        (actual[0] if n > 1 else actual)[tuple(coords)] = counterexample(trial.name, case.name)[0]
        verdict = evaluate_outputs(actual, expected, high, spec=workload.tolerance).to_dict()
        row = {"status": "numerical_failed", "metadata": {"numerical_verdict": verdict}}
        assert detected_control(row, trial), asdict(trial)
        assert not detected_control(dict(row, status="worker_failed"), trial)
        if n > 1:
            verdict["leaves"][1]["passed"] = False
            assert not detected_control(row, trial)
            verdict["leaves"][1]["passed"] = True
        verdict["leaves"][0]["first_failure"]["compiled"] = 1234
        assert not detected_control(row, trial)

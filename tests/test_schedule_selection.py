from types import SimpleNamespace
import pytest
import numpy as np

from intentbench.loading import load_workload
from intentbench.studies import tuning
from intentbench.workloads import schedules
from intentbench.model import Case


def report(n, chosen):
    family = "levels/execution/cpu::ordered-owners"
    return {"decisions": [dict(family=family, structure=chosen)],
            "candidates": [dict(family=family, candidate=str(i), eliminated=i == 1)
                           for i in range(n)]}


def test_budget_covers_first_and_default_without_reordering():
    actual = tuning.candidates(report(23, "7"))[-1]
    assert len(set(actual)) == len(actual) == 8
    assert actual[0] == "0" and "7" in actual and "1" not in actual
    assert actual == sorted(actual, key=int)
    assert tuning.candidates(report(3, "2"))[-1] == ["0", "2"]
    with pytest.raises(ValueError, match="inconsistent"):
        tuning.candidates(report(3, "1"))


def test_all_coordinates_load_the_registered_program():
    trials = list(tuning.trials())
    assert len({t.path for t in trials}) == len(trials) == 5 * 4 * 5
    development = {(t.name, t.case) for t in trials if t.tier != "held_out"}
    assert len([t for t in trials if t.tier == "held_out"]) == 20
    assert not any((t.name, t.case) in development for t in trials if t.tier == "held_out")
    for trial in trials:
        workload = load_workload(trial.workload)
        assert "intent:" + trial.target in workload.implementations
        assert [c.name for c in workload.cases].count(trial.case) == 1


def test_launch_and_structure_share_one_budget():
    r = report(12, "7")
    family = r["decisions"][0]["family"]
    r.update(model_decisions=report(12, "6")["decisions"],
             runtime_identity=dict(structures={family: "7"}, row_id=2),
             schedule=dict(entries=[dict(structure="3", row_id=0, rejected="resources")]))
    _, selected, pairs = tuning.candidates(r, budget=4)
    assert selected == dict(structure="7", row_id=2)
    assert pairs[:3] == [dict(structure="0", row_id=0), selected, dict(structure="6", row_id=0)]
    assert len(pairs) == 4 and all(p["structure"] not in ("1", "3") for p in pairs)
    assert not tuning.matches(dict(r["runtime_identity"], row_id=0), family, selected)
    for choice in pairs:
        cfg = tuning._fixed(family, choice)
        assert cfg["tuning"] == {"fixed": {"row_id": choice["row_id"]}}


def test_no_search_on_withheld_inputs(monkeypatch):
    calls = []
    def invoke(request, directory, *args, **kwargs):
        calls.append(directory)
        return [{"median_ms": 7., "metadata": {"selection": report(3, "2")}}], .1, True
    monkeypatch.setattr(tuning, "_invocation", invoke)
    _, result, ok = tuning.evaluate(SimpleNamespace(target="mojo", tier="held_out"), None)
    assert ok and calls == ["default"] and result["searched"] == 0
    assert result["stage"] == "default" and result["blind_ms"] == 7.
    assert "within_five_percent" not in result


def test_judge_winner_only_on_independent_replay(monkeypatch):
    trace = report(3, "2")
    family = trace["decisions"][0]["family"]
    def invoke(request, directory, arms, baseline, configs, **kwargs):
        values = {"default": [5.], "enumeration": [1., 2.], "evaluation": [3., 2., 2.]}
        rows = []
        for key, value in zip(arms, values[directory], strict=True):
            fixed = configs.get(key)
            selected = fixed["nodes"]["cpu"]["decisions"][family]["candidate"] if fixed else "2"
            rows.append(dict(implementation=key, median_ms=value, metadata={"selection": {
                **trace, "runtime_identity": {"structures": {family: selected}}}}))
        return rows, .1, True
    monkeypatch.setattr(tuning, "_invocation", invoke)
    _, result, ok = tuning.evaluate(SimpleNamespace(target="mojo", tier="small"), None)
    assert ok and result["winner"] == "0"
    assert result["relative_latency"] == 1.5 and not result["within_five_percent"]
    assert result["search_run_wall_s"] == .1
    assert "search_wall_break_even_calls" not in result


def test_grouped_reference_shares_keys_across_the_correct_heads():
    q = np.ones((1, 4, 1, 1), "e")
    k = np.ones((1, 2, 2, 1), "e")
    v = np.array([1., 5., 2., 8.], "e").reshape(k.shape)
    y = schedules.oracle("grouped_attention", Case("pair"), (q, k, v, 1.))
    np.testing.assert_array_equal(y.ravel(), [3., 3., 5., 5.])

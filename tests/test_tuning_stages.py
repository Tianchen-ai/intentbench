"""Exercise the locked-default protocol without opening a withheld input."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import pytest

from intentbench.studies import rebuild, tuning
from intentbench.studies.matrix import Trial


def trial(tier="held_out"):
    return Trial("tuning", "fixture", "schedules/fixture", "synthetic", "mojo", tier, seed=7)


FAMILY = "levels/execution/cpu::test"
DEFAULT = "intent:mojo"


def row(t, label=DEFAULT, *, choice="b", latency=6., baseline=None):
    result = dict(workload=t.workload, case=t.case, implementation=label, status="passed",
                  correctness="passed", device="cpu", scope="operator", method="host",
                  samples_ms=[latency], median_ms=latency, baseline=baseline, metadata=dict(
                      seed=t.seed, machine="A", threads=8, selection=dict(
                          decisions=[dict(family=FAMILY, structure="b")],
                          candidates=[dict(family=FAMILY, candidate=v, eliminated=False) for v in "abc"],
                          runtime_identity=dict(structures={FAMILY: choice}, row_id=2))))
    if baseline is not None:
        result.update(baseline_ms=2., speedup=2./latency)
    return result


def locked(tmp_path, t):
    root = tmp_path / "blind"
    d = root / "cases" / t.path / "default"
    d.mkdir(parents=True)
    original = row(t)
    (d / "results.json").write_text(json.dumps({"results": [original]}))
    summary = dict(decisions=original["metadata"]["selection"]["decisions"], budget=tuning.BUDGET,
                   stage="default", searched=0, blind_ms=6., held_out=t.tier == "held_out")
    original["metadata"].update(phase="default", study=dict(
        suite="revision", trial=asdict(t), tuning=summary, record="cases/" + str(t.path) + "/default"))
    command = dict(suite="revision", executed=1, planned=1)
    (root / "results.json").write_text(json.dumps(
        dict(created_at="2026-01-01T00:00:00+00:00", command=command, results=[original])))
    return root


@pytest.mark.parametrize("best,small,suffix", [
    (2, 4, "matched"), (4, 4, "winner"), (2, 0, "first"), (2, 1, "matched"),
])
def test_nested_search_replays_the_four_slot_choice_independently(tmp_path, monkeypatch, best, small, suffix):
    t = trial()
    default = row(t)
    selection = default["metadata"]["selection"]
    selection.update(model_decisions=selection["decisions"],
                     candidates=[dict(family=FAMILY, candidate=v, eliminated=False) for v in "abcdefgh"],
                     schedule={"budget": 4, "entries": []})
    stages = []
    def measure(request, phase, arms, baseline, configs, *, rounds):
        stages.append(phase)
        if phase == "default":
            result = deepcopy(default)
            result["metadata"]["phase"] = phase
            return [result], .1, True
        result = []
        for i, key in enumerate(arms):
            if phase == "enumeration":
                latency = 1. if i == best else 1.5 if i == small else 4.
            else:
                latency = 2.2 if key == DEFAULT else 2. if key == baseline else 2.16
            cfg = configs.get(key)
            choice = cfg["nodes"]["cpu"]["decisions"][FAMILY]["candidate"] if cfg else "b"
            r = row(t, key, latency=latency, choice=choice, baseline=baseline)
            r["metadata"]["phase"] = phase
            if cfg:
                r["metadata"]["selection"]["runtime_identity"]["row_id"] = cfg["tuning"]["fixed"]["row_id"]
            result.append(r)
        if phase == "enumeration":
            for r in result:
                r.update(baseline_ms=result[0]["median_ms"], speedup=result[0]["median_ms"] / r["median_ms"])
        return result, .2, True

    monkeypatch.setattr(tuning, "_invocation", measure)
    blind, lock, ok = tuning.evaluate(t, None, default_only=True)
    assert ok and stages == ["default"] and lock["matched_budget"] == 4
    original = tmp_path / "default.json"
    original.write_text(json.dumps({"results": blind}))
    blind[0]["metadata"]["study"] = {"tuning": lock}
    rows, summary, ok = tuning.evaluate(
        t, SimpleNamespace(output=tmp_path / "next"), locked=(blind[0], original, "2026-01-01"))
    assert ok and stages == ["default", "enumeration", "evaluation"]
    assert summary["matched_indices"] == [0, 1, 4, 7]
    assert summary["winner"] == summary["budgeted"][best]
    assert summary["matched_winner"] == summary["budgeted"][small]
    assert summary["matched_arm"] == suffix
    assert summary["relative_latency"] == 1.1
    assert summary["matched_relative_latency"] == pytest.approx(2.2 / (2. if suffix == "winner" else 2.16))
    for r in rows:
        r["metadata"]["study"] = {"tuning": summary}
    state, comparisons = rebuild._classify(t, rows, {})
    assert state == "same_run" and len(comparisons) == 2 + (suffix == "matched")
    summary["matched_ms"] += 1
    with pytest.raises(ValueError, match="matched latency"):
        rebuild._classify(t, rows, {})
    summary["matched_indices"][2] = 3
    with pytest.raises(ValueError, match="preselected"):
        rebuild._classify(t, rows, {})


@pytest.mark.parametrize("budget", [2, 4])
def test_small_comparison_never_adds_or_reorders_a_candidate(budget):
    assert tuning.matched_budget({"model_decisions": [], "schedule": {"budget": budget}}) == budget
    for n in range(1, 9):
        for default in range(n):
            indices = tuning.matched_indices(list(range(n)), default, budget)
            assert len(indices) == min(budget, n)
            assert indices == sorted(set(indices)) and {0, default} <= set(indices)
    with pytest.raises(ValueError, match="budget"):
        tuning.matched_budget({"model_decisions": [], "schedule": {"budget": 8}})


def continue_with_workers(tmp_path, t, monkeypatch, drift=None):
    source = locked(tmp_path, t)
    data = (source / "results.json").read_bytes()
    bound = tuning.load_defaults(source, [t])[t.path]
    seen = []

    def measure(request, phase, arms, baseline, configs, *, rounds):
        seen.append((phase, rounds))
        result = []
        times = {"enumeration": (1., 4., 3.), "evaluation": (2.1, 2., 2.)}
        for key, ms in zip(arms, times[phase], strict=True):
            choice = configs[key]["nodes"]["cpu"]["decisions"][FAMILY]["candidate"] if key in configs else "b"
            record = row(t, key, latency=ms, choice=choice, baseline=baseline)
            meta = record["metadata"]
            meta["phase"] = phase
            if phase == "evaluation" and key == DEFAULT and drift:
                drift(meta)
            result.append(record)
        return result, .3, True

    monkeypatch.setattr(tuning, "_invocation", measure)
    directory = tmp_path / "second"
    rows, summary, ok = tuning.evaluate(t, SimpleNamespace(output=directory), locked=bound)
    assert ok and seen == [("enumeration", 2), ("evaluation", 3)]
    assert (source / "results.json").read_bytes() == data
    assert (directory / "default/results.json").read_bytes() == bound[1].read_bytes()
    for record in rows:
        record["metadata"]["study"] = dict(trial=asdict(t), suite="revision", tuning=summary)
    return rows, summary


@pytest.mark.parametrize("tier", ["small", "held_out"])
def test_frozen_default_is_not_retimed_as_the_search_winner(tmp_path, monkeypatch, tier):
    t = trial(tier)
    rows, summary = continue_with_workers(tmp_path, t, monkeypatch)
    assert summary["blind_ms"] == 6. and summary["winner"] == "a"
    assert summary["searched"] == 3 and summary["stage"] == "evaluation"
    assert summary["relative_latency"] == 1.05 and summary["within_five_percent"]
    state, comparisons = rebuild._classify(t, rows, {})
    assert state == "same_run" and len(comparisons) == 2
    altered = deepcopy(rows)
    altered[-1]["metadata"]["selection"]["runtime_identity"]["structures"][FAMILY] = "b"
    with pytest.raises(ValueError, match="replay decision"):
        rebuild._classify(t, altered, {})
    rows[0]["metadata"]["contention"] = {"warn": True}
    assert rebuild._classify(t, rows, {}) == ("warning", [])


@pytest.mark.parametrize("mutation", ["seed", "trial", "median", "choice", "duplicate", "output", "budget"])
def test_default_record_must_agree_with_its_worker_and_trial(tmp_path, mutation):
    t = trial()
    root = locked(tmp_path, t)
    data = json.loads((root / "results.json").read_text())
    record = data["results"][0]
    meta = record["metadata"]
    if mutation == "seed":
        meta["seed"] += 1
    elif mutation == "trial":
        t = replace(t, case="other")
    elif mutation == "median":
        record["median_ms"] = 17.
    elif mutation == "choice":
        meta["selection"]["runtime_identity"]["structures"][FAMILY] = "a"
    elif mutation == "duplicate":
        data["results"].append(record)
    elif mutation == "budget":
        meta["study"]["tuning"]["budget"] += 1
    else:
        meta["threads"] = 4
    (root / "results.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        tuning.load_defaults(root, [t])


@pytest.mark.parametrize("drift", [
    lambda meta: meta.update(machine="B"),
    lambda meta: meta["selection"]["runtime_identity"].update(row_id=1),
])
def test_drift_across_the_two_runs_is_rejected(tmp_path, monkeypatch, drift):
    with pytest.raises(ValueError, match="changed after"):
        continue_with_workers(tmp_path, trial(), monkeypatch, drift)


@pytest.mark.parametrize("role", ["first", "winner"])
@pytest.mark.parametrize("change", [{"native": {"num_stages": 1}}, {"row_id": 9}])
def test_replayed_launch_must_match_the_enumerated_candidate(tmp_path, monkeypatch, role, change):
    t = trial("small")
    rows, _ = continue_with_workers(tmp_path, t, monkeypatch)
    replay = {r["implementation"]: r for r in rows if r["metadata"]["phase"] == "evaluation"}
    assert tuning.replay_agreement(rows, "mojo") is False
    replay[DEFAULT + "@" + role]["metadata"]["selection"]["runtime_identity"].update(change)
    with pytest.raises(ValueError, match="enumerated"):
        rebuild._classify(t, rows, {})


def test_matching_schedules_ignore_selection_mode_but_keep_all_decisions():
    t = trial("small")
    rows = [row(t), row(t, DEFAULT + "@winner")]
    for item, mode in zip(rows, ["forced", "automatic"]):
        item["metadata"]["phase"] = "evaluation"
        item["metadata"]["selection"]["runtime_identity"]["row_selection"] = mode
    assert tuning.replay_agreement(rows, "mojo") is True
    rows[-1]["metadata"]["selection"]["runtime_identity"]["structures"]["another"] = "choice"
    assert tuning.replay_agreement(rows, "mojo") is False
    rows[0]["metadata"].pop("selection")
    assert tuning.replay_agreement(rows, "mojo") is None

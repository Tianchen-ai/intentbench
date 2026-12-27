import gzip
import json
import math

import pytest

from intentbench.studies.agent_results import (
    ARMS, LANGUAGES, MODELS, aggregate_samples, read_table, rebuild, summarize, write_table,
)


def fixture(tasks, models):
    sessions = {}
    runs = {}
    for t in tasks:
        for m in models:
            for lang in LANGUAGES:
                sessions[m, t, lang] = dict(model=m, task=t, language=lang, status="submitted",
                                            elapsed_s="30", lookup_requests="1", feedback_rounds="0")
            for arm in ARMS:
                runs[m, t, arm] = dict(model=m, task=t, arm=arm, outcome="accepted", compiled="1",
                                       executed="1", numerical="1", signature="1", pairing_note="",
                                       candidate_ms="2", reference_ms="3", speedup="1.5")
    return sessions, runs


def fail(r):
    r.update(outcome="incorrect", numerical="0", candidate_ms="", reference_ms="", speedup="")


def test_paired_median():
    seq = [[x] * 7 + [500] for x in (2, 5, 7, 4)]
    assert aggregate_samples(seq) == (3, 6, 2)
    for bad in (seq[:3], [[]] * 4, [[math.nan] * 10] * 4, [[0.0] * 200] * 4):
        with pytest.raises(ValueError):
            aggregate_samples(bad)


def test_one_submission_two_targets_complete_denominator():
    items = ["a", "b", "c", "d", "e", "f"]
    s, r = fixture(items, ["m"])
    fail(r["m", "b", "intent_cutile"])
    fail(r["m", "c", "direct"])
    fail(r["m", "d", "intent_triton"])
    fail(r["m", "d", "direct"])
    r["m", "e", "direct"]["pairing_note"] = "different arithmetic"
    r["m", "f", "intent_triton"].update(reference_ms="10", candidate_ms="5", speedup="2")
    stats, pairs, stages, reasons = summarize(items, s, r, ["m"])
    assert stats["m"]["direct"] == 4
    assert stats["m"]["dual_intent"] == 4
    assert stats["m"]["both"] == 3
    assert stats["m"]["paired"] == 2
    assert stats["m"]["excluded_pairs"] == ["e"]
    assert stats["m"]["performance"]["direct"]["comparable_accepted_count"] == 3
    assert stats["m"]["performance"]["intent_triton"]["comparable_accepted_count"] == 3
    assert stats["m"]["performance"]["intent_triton"]["comparable_accepted_gmean"] == pytest.approx(4.5**(1/3))
    assert stats["m"]["neither"] == 1
    assert [v["task"] for v in pairs] == ["a", "f"]
    assert stats["m"]["performance"]["intent_triton"]["paired_gmean"] == pytest.approx(3**0.5)
    assert stats["m"]["performance"]["intent_triton"]["paired_over_direct"] == pytest.approx(0.4**0.5)
    assert stages[0]["accepted"] == 4
    assert sum(r["tasks"] for r in reasons) == 4


def test_incomparable_unpaired_task_counts_for_coverage_only():
    items = ["shared", "dsl_only"]
    s, r = fixture(items, ["m"])
    fail(r["m", "dsl_only", "direct"])
    r["m", "dsl_only", "intent_triton"]["pairing_note"] = "different arithmetic"
    stats, pairs, _, _ = summarize(items, s, r, ["m"])
    assert stats["m"]["dual_intent"] == 2
    assert stats["m"]["excluded_pairs"] == []
    assert stats["m"]["excluded_performance"] == ["dsl_only"]
    assert [x["task"] for x in pairs] == ["shared"]
    for arm in ARMS[1:]:
        assert stats["m"]["performance"][arm]["comparable_accepted_count"] == 1


def test_reject_omissions_and_inconsistent_success():
    s, r = fixture(["a"], ["m"])
    with pytest.raises(ValueError):
        summarize(["a", "b"], s, r, ["m"])
    r["m", "a", "direct"]["numerical"] = "0"
    with pytest.raises(ValueError):
        summarize(["a"], s, r, ["m"])
    r["m", "a", "direct"]["numerical"] = "1"
    s["m", "a", "intentdsl"]["status"] = "timeout"
    with pytest.raises(ValueError):
        summarize(["a"], s, r, ["m"])


def test_duplicate_row(tmp_path):
    path = tmp_path / "input.csv"
    write_table(path, [{"task": "a"}, {"task": "a"}])
    with pytest.raises(ValueError, match="duplicate row"):
        read_table(path, ["task"])


def test_complete_tables_are_rebuilt_from_gpu_events(tmp_path):
    tasks = [f"task_{i}" for i in range(100)]
    s, r = fixture(tasks, MODELS)
    (tmp_path / "materials").mkdir()
    (tmp_path / "materials/order.json").write_text(json.dumps(tasks))
    write_table(tmp_path / "submissions.csv", s.values())
    write_table(tmp_path / "observations.csv", r.values())
    with gzip.open(tmp_path / "events.jsonl.gz", "wt") as f:
        for m, t, arm in r:
            f.write(json.dumps(dict(model=m, task=t, arm=arm,
                                    abba_ms=[[x] * 9 for x in (1, 2, 4, 3)])) + "\n")
    results = rebuild(tmp_path, tmp_path / "tables")
    report = (tmp_path / "tables/results.md").read_text()
    assert "IntentDSL to cuTile" in report
    assert "| glm-5.3-flash | IntentDSL to cuTile | 100 | 100 | 1.500× |" in report
    assert all(f"| {m} | 100 | 100 | 100 | +0.0 |" in report for m in MODELS)
    assert len(read_table(tmp_path / "tables/paired.csv", ["model", "task"])) == 200
    assert all(x["paired"] == 100 for x in results.values())
    r[MODELS[0], tasks[0], "direct"].update(reference_ms="9", speedup="4.5")
    write_table(tmp_path / "observations.csv", r.values())
    with pytest.raises(ValueError, match="disagree"):
        rebuild(tmp_path, tmp_path / "rejected")

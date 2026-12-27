"""Installed artifact selections must preserve the underlying registered contracts."""
from collections import Counter
from dataclasses import asdict
import json

import pytest

from intentbench.cli import main
from intentbench.registry import workloads
from intentbench.studies import artifact, historical, product, revision


def test_profiles_match_original_trials_and_reserve_tuning_holdouts():
    original = {name: {t.path: t for t in study.trials()} for name, study in (
        ("historical", historical), ("product", product), ("revision", revision)
    )}
    paths = set()
    groups = set()
    for model, suite, t in artifact.representatives():
        assert t == original[suite][t.path]
        assert t.tier != "held_out"
        assert t.target in artifact.TARGETS[model]
        assert (model, suite, t.path) not in paths
        paths.add((model, suite, t.path))
        if model == "RISC-V":
            assert t.workload.startswith("vector-source/")
        if model == "K1":
            assert not t.workload.startswith("vector-source/")
        if suite == "revision":
            groups.add(t.family)
    assert groups == {"correctness", "generalization", "attribution", "tuning"}


@pytest.mark.parametrize("model", list(artifact.TARGETS))
def test_artifact_plan_is_device_specific(model, capsys):
    assert main(["run", "--suite", "artifact", "--model", model, "--plan"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows and all(item["trial"]["target"] in artifact.TARGETS[model] for item in rows)
    assert {item["suite"] for item in rows} == (
        {"historical", "revision"} if model == "RISC-V" else {"historical", "product", "revision"})
    controls = [row["trial"] for row in rows if row["trial"]["name"] == "linear_rescaling"]
    if model not in ("K1", "RISC-V"):
        assert [(t["case"], bool(t["witness"])) for t in controls] == [("T64", False), ("T65", True)]


def test_artifact_refuses_unplanned_devices_and_held_out():
    prefix = ["run", "--suite", "artifact", "--model", "x86", "--plan"]
    with pytest.raises(ValueError, match="target"):
        main(prefix + ["--target", "triton"])
    with pytest.raises(ValueError, match="no artifact"):
        main(prefix + ["--tier", "held_out"])


def test_artifact_dispatches_registered_studies_and_keeps_failed_group(tmp_path, monkeypatch):
    seen = []

    def record(args, entries, environment, measurement, implementations, oracle_environment):
        assert not measurement.enabled and args.check_reference
        assert args.output == tmp_path / args.suite
        assert args.model == ("x86" if args.suite == "historical" else None)
        seen.extend((args.suite, asdict(t)) for t in entries)
        return int(args.suite == "product")

    monkeypatch.setattr(artifact, "run_matrix", record)
    argv = ["run", "--suite", "artifact", "--model", "x86", "--target", "mojo",
            "--device", "cpu", "--check-only", "--check-reference", "--output", str(tmp_path)]
    assert main(argv) == 1
    assert Counter(group for group, _ in seen) == {"historical": 1, "product": 1, "revision": 6}
    manifest = json.loads((tmp_path / "artifact.json").read_text())
    assert manifest["results"]["product"]["exit_code"] == 1
    assert manifest["results"]["revision"]["path"] == "revision/results.json"
    with pytest.raises(FileExistsError):
        main(argv)


def test_inventory_retains_all_registered_workloads(monkeypatch):
    from intentbench import suites
    monkeypatch.setattr(suites, "product_exits", lambda environment: {})
    groups = suites._build_suites()
    assert groups["inventory"] == set(workloads())
    assert groups["artifact"] and groups["artifact"] < groups["inventory"]

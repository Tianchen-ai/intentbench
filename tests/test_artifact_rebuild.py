"""Small synthetic CLI records exercise the offline arithmetic and exclusion rules."""
import csv
from dataclasses import asdict
import json
from statistics import median
from xml.etree import ElementTree

import pytest

from intentbench.cli import main
from intentbench.studies import artifact, rebuild, revision


@pytest.fixture(scope="module")
def profiles():
    return {(s, t.name, t.tier): t for m, s, t in artifact.representatives() if m == "x86"}


def participant(t, arm, samples=(), *, suite="revision", position=0, reference=None, anchor=None):
    method = "host"
    value = median(samples) if samples else None
    rounds = [dict(round=i, position=position, method=method, samples_ms=[v], median_ms=v)
              for i, v in enumerate(samples)]
    return dict(workload=t.workload, case=t.case, implementation=arm, status="passed",
                correctness="passed", stage="complete", device="cpu", method=method, scope="host_call",
                samples_ms=samples, median_ms=value, baseline=reference, baseline_ms=anchor,
                speedup=anchor / value if anchor else None, metadata=dict(
                    seed=t.seed, cache_policy="warm", rounds=rounds,
                    study=dict(suite=suite, trial=asdict(t), record="cases/" + str(t.path))))


def aggregate(tmp_path, rows, suite="revision", planned=1, executed=1):
    file = tmp_path / "results.json"
    file.write_text(json.dumps(dict(command=dict(suite=suite, planned=planned, executed=executed),
                                    results=rows)))
    return file


def historical(profiles, samples=(2.75, 3.25)):
    t = profiles["historical", "relu", "mojo"]
    return [participant(t, name, times, suite="historical", reference="torch", position=i, anchor=6.)
            for i, (name, times) in enumerate([("intent:mojo", samples), ("torch", [6., 6.])])]


def test_launch_evidence_is_per_step_and_reconstructable(tmp_path, profiles):
    rows = historical(profiles)
    rows[0]["metadata"]["selection"] = dict(steps=[
        dict(op="fill"),
        dict(op="call", winner_row_id=0, native_resources=[
            dict(row_id="pre_stage", observed=dict(shared_bytes=0)),
            dict(row_id=0, requested=dict(num_warps=4), observed=dict(registers_per_thread=131)),
            dict(row_id=2, rejected="out_of_resources")]),
        dict(op="call", winner_row_id=0, native_resources=[
            dict(row_id=0, observed=dict(warps=8, triton_n_spills=0))])])
    src = aggregate(tmp_path, rows, "historical")
    dest = tmp_path / "rebuilt"
    assert "native_resources.csv" in rebuild.rebuild([src], dest)
    with (dest / "native_resources.csv").open() as f:
        native = list(csv.DictReader(f))
    assert [(r["step"], r["row_id"], r["selected"]) for r in native] == [
        ("1", "pre_stage", "False"), ("1", "0", "True"),
        ("1", "2", "False"), ("2", "0", "True")]
    assert native[0]["shared_bytes"] == "0" and not native[1]["shared_bytes"]
    assert native[1]["requested_warps"] == "4" and not native[1]["warps"]
    assert native[2]["rejected"] == "out_of_resources"
    assert native[3]["triton_n_spills"] == "0" and native[3]["warps"] == "8"
    rebuild.rebuild([src], dest, verify=True)


def test_resource_rows_cannot_duplicate_or_select_a_rejected_launch():
    repeated = dict(row_id=2, observed={})
    with pytest.raises(ValueError, match="duplicate native"):
        list(rebuild._native_rows(dict(native_resources=[repeated, repeated])))
    with pytest.raises(ValueError, match="rejected launch"):
        list(rebuild._native_rows(dict(winner_row_id=0, native_resources=[
            dict(row_id=0, rejected="out_of_resources")])))


def test_legacy_two_round_drift_is_rebuilt_from_samples_without_mutating_evidence(tmp_path, profiles):
    rows = historical(profiles, [2., 4.])
    for r in rows:
        r["metadata"]["contention"] = {"warn": False, "iqr_ms": 0.}
    file = aggregate(tmp_path, rows, "historical")
    before = file.read_bytes()
    tables = rebuild._tables([file])
    assert tables["trials"][0]["state"] == "paired"
    assert len(tables["comparisons"]) == 1 and len(tables["participants"]) == 2
    first, second = tables["participants"]
    assert first["warning"] and first["round_drift_warn"] and not second["warning"]
    assert first["round_drift_ms"] == 2 and first["relative_round_drift"] == 1
    assert file.read_bytes() == before


@pytest.mark.parametrize("index", [0, 1])
def test_dispersion_keeps_identical_estimator_without_admitting_occupied_windows(tmp_path, profiles, index):
    rows = historical(profiles)
    before = rebuild._tables([aggregate(tmp_path, rows, "historical")])["comparisons"]
    assert before
    m = rows[index]["metadata"]
    m["contention"] = dict(warn=True, dispersion_warn=True, occupancy_warn=False)
    tables = rebuild._tables([aggregate(tmp_path, rows, "historical")])
    assert tables["participants"][index]["warning"]
    assert before == tables["comparisons"]
    m["contention"]["occupancy_warn"] = True
    assert not rebuild._tables([aggregate(tmp_path, rows, "historical")])["comparisons"]
    m["contention"]["occupancy_warn"] = False
    m["gpu_window"] = dict(ok=True, errors=[], paused=[10], resumed=[], exited=[])
    assert not rebuild._tables([aggregate(tmp_path, rows, "historical")])["comparisons"]
    m["gpu_window"]["resumed"] = [10]
    assert before == rebuild._tables([aggregate(tmp_path, rows, "historical")])["comparisons"]


def test_inventory_includes_unexecuted_coordinates_without_running_them(tmp_path, profiles):
    from collections import Counter
    from intentbench.studies import historical as history, product

    rows = historical(profiles)
    rows[0]["metadata"].update(author_program="relu", contention={"warn": True})
    source = aggregate(tmp_path, rows, "historical")
    folder = tmp_path / "reports"
    command = ["artifact", "rebuild", str(source), "--output", str(folder), "--inventory"]
    assert main(command) == main([*command, "--verify"]) == 0
    with (folder / "inventory.csv").open() as file:
        items = list(csv.DictReader(file))
    assert Counter(r["suite"] for r in items) == {
        name: len(list(module.trials())) for name, module in (
            ("historical", history), ("product", product), ("revision", revision))}
    assert sum(int(r["positions"]) for r in items if r["suite"] == "historical") == 590
    held = [r for r in items if r["held_out"] == "True"]
    assert len(held) == 20 and all(r["state"] == "unrun" for r in held)
    seen, = [r for r in items if r["state"] != "unrun"]
    assert seen["state"] == "warning" and seen["observations"] == "1"
    assert not (folder / "comparisons.csv").exists()


@pytest.mark.parametrize("error", ["author", "source", "cache", "timer", "input", "seed"])
def test_inventory_rejects_consistent_but_wrong_historical_bindings(tmp_path, profiles, error):
    from intentbench.studies import historical as history

    rows = historical(profiles)
    other = next(t for t in history.trials() if t.target == "mojo" and t.name != "relu")
    for row in rows:
        meta = row["metadata"]
        meta["author_program"] = "relu"
        if error == "source":
            meta["study"]["trial"]["records"] = other.records
        elif error == "author":
            meta["author_program"] = "another_program"
        elif error == "cache":
            meta["cache_policy"] = "flush_cpu_64m"
        elif error == "timer":
            row["method"] = "cpu_native_monotonic"
            for r in meta["rounds"]:
                r["method"] = row["method"]
        elif error == "input":
            row["case"] += "-other"
        elif error == "seed":
            meta["study"]["trial"]["seed"] = meta["seed"] = 999
    source = aggregate(tmp_path, rows, "historical")
    assert rebuild._tables([source])["trials"][0]["state"] == "paired"
    with pytest.raises(ValueError, match="differs"):
        rebuild._tables([source], inventory=True)


def test_inventory_checks_pass_sides_and_configuration_order(tmp_path):
    from intentbench.studies import historical as history

    t = next(t for t in history.trials() if t.family == "passes" and t.target == "mojo")
    rows = [participant(t, arm, suite="historical") for arm in t.configurations]
    for row, key in zip(rows, reversed(t.records), strict=True):
        row["metadata"]["study"]["historical_key"] = key
    with pytest.raises(ValueError, match="intervention key"):
        rebuild._tables([aggregate(tmp_path, rows, "historical")], inventory=True)
    for row, key in zip(rows, t.records, strict=True):
        study = row["metadata"]["study"]
        study["historical_key"] = key
        study["trial"]["configurations"] = dict(reversed(t.configurations.items()))
    with pytest.raises(ValueError, match="current study definition"):
        rebuild._tables([aggregate(tmp_path, rows, "historical")], inventory=True)


def test_inventory_checks_overrides_with_the_same_generated_case_label(tmp_path):
    from intentbench.studies import product

    t = next(t for t in product.trials() if t.target == "mojo" and t.parameters)
    row = participant(t, "intent:mojo", suite="product")
    row.update(parameters=dict(t.parameters), case="resolved-case")
    row["parameters"][next(iter(t.parameters))] += 1
    with pytest.raises(ValueError, match="registered case"):
        rebuild._tables([aggregate(tmp_path, [row], "product")], inventory=True)


def test_rebuild_is_deterministic_and_rechecks_all_derived_files(tmp_path, profiles):
    source = aggregate(tmp_path, historical(profiles), "historical", planned=2)
    folder = tmp_path / "report"
    command = ["artifact", "rebuild", str(source), "--output", str(folder)]
    assert main(command) == 0
    assert main([*command, "--verify"]) == 0
    ElementTree.parse(folder / "speedups.svg")
    ElementTree.parse(folder / "outcomes.svg")
    with (folder / "comparisons.csv").open() as f:
        row, = csv.DictReader(f)
    assert float(row["speedup"]) == 2.0
    assert float(row["paired_speedup"]) == pytest.approx(((6 / 2.75) * (6 / 3.25))**0.5)
    assert float(row["lo95"]) == pytest.approx(6 / 3.25)
    assert float(row["hi95"]) == pytest.approx(6 / 2.75)
    with (folder / "sources.csv").open() as f:
        assert next(csv.DictReader(f))["pending"] == "1"
    with pytest.raises(FileExistsError):
        main(command)
    (folder / "unused.csv").touch()
    with pytest.raises(ValueError, match="stale"):
        main([*command, "--verify"])
    (folder / "unused.csv").unlink()
    (folder / "trials.csv").write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        main([*command, "--verify"])


@pytest.mark.parametrize("state", ["warning", "failed", "unavailable", "incomplete"])
def test_diagnostics_keep_the_trial_and_exclude_ratios(tmp_path, profiles, state):
    rows = historical(profiles)
    if state == "warning":
        rows[0]["metadata"]["contention"] = {"warn": True}
    elif state == "failed":
        rows[0]["correctness"] = "failed"
    elif state == "unavailable":
        rows[0]["status"] = "environment_missing"
    else:
        rows[1]["scope"] = "operator"
    source = aggregate(tmp_path, rows, "historical")
    tables = rebuild._tables([source])
    assert tables["groups"][0][state] == 1
    assert len(tables["participants"]) == 2 and not tables["comparisons"]
    assert "speedups.svg" not in rebuild.rebuild([source], tmp_path / "report")


def test_reconstruction_rejects_mixed_runs_or_tampering(tmp_path, profiles):
    rows = historical(profiles)
    source = aggregate(tmp_path, rows, "historical")
    with pytest.raises(ValueError, match="duplicate"):
        rebuild._tables([source, source])
    rows[0]["metadata"]["rounds"][1]["samples_ms"][0] *= 2
    with pytest.raises(ValueError, match="round medians"):
        rebuild._tables([aggregate(tmp_path, rows, "historical")])
    rows = historical(profiles)
    rows[0]["speedup"] *= 2
    with pytest.raises(ValueError, match="baseline"):
        rebuild._tables([aggregate(tmp_path, rows, "historical")])
    rows = historical(profiles)
    rows[0]["metadata"]["seed"] = 999
    with pytest.raises(ValueError, match="input"):
        rebuild._tables([aggregate(tmp_path, rows, "historical")])


def test_cli_check_and_timing_are_separate_from_the_registered_trial(tmp_path, profiles):
    t = profiles["historical", "relu", "mojo"]
    row = participant(t, "intent:mojo", suite="historical")
    source = aggregate(tmp_path, [row], "historical")
    data = json.loads(source.read_text())
    assert "check_only" not in rebuild._tables([source])["sources"][0]
    assert not data["results"][0]["metadata"]["study"]["trial"]["check_only"]
    for check, reference, expected in [(True, False, "verified"), (True, True, "incomplete"),
                                       (False, False, "incomplete")]:
        data["command"].update(check_only=check, check_reference=reference)
        source.write_text(json.dumps(data))
        tables = rebuild._tables([source])
        assert tables["sources"][0]["check_only"] is check
        assert tables["sources"][0]["check_reference"] is reference
        assert tables["trials"][0]["state"] == expected
        assert not tables["comparisons"]
    data["command"]["check_only"] = "False"
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="inconsistent study mode"):
        rebuild._tables([source])
    data["command"]["check_only"] = True
    data["results"] = historical(profiles)
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unexpected timing"):
        rebuild._tables([source])


def test_check_only_manifest_and_negative_control(tmp_path, profiles):
    short, exposed = [profiles["revision", "linear_rescaling", name] for name in ("T64", "T65")]
    rows = [participant(t, "intent:mojo") for t in (short, exposed)]
    wrong, correct = revision.counterexample(exposed.name, exposed.case)
    failure = dict(coordinates=[0], compiled=wrong, reference=correct)
    rows[1].update(status="numerical_failed", correctness="failed")
    rows[1]["metadata"]["study"]["control_detected"] = True
    rows[1]["metadata"]["numerical_verdict"] = dict(leaves=[
        dict(passed=False, criterion="failed", atol=0., rtol=0., first_failure=failure),
        dict(passed=True)])
    manifest = dict(model="x86", check_only=True, check_reference=True,
                    trials=[dict(suite="revision", trial=asdict(t)) for t in (short, exposed)],
                    results=dict(revision=dict(path="revision/results.json", exit_code=0)))
    (tmp_path / "artifact.json").write_text(json.dumps(manifest))
    target = tmp_path / "revision"
    target.mkdir()
    aggregate(target, rows, planned=2, executed=2)
    data = rebuild._tables([tmp_path])
    assert [t["state"] for t in data["trials"]] == ["control_short", "control_detected"]
    assert not data["comparisons"]
    aggregate_data = json.loads((target / "results.json").read_text())
    aggregate_data["command"]["check_only"] = False
    (target / "results.json").write_text(json.dumps(aggregate_data))
    with pytest.raises(ValueError, match="inconsistent study mode"):
        rebuild._tables([tmp_path])
    failure["coordinates"] = [1]
    aggregate(target, rows, planned=2, executed=2)
    assert rebuild._tables([tmp_path])["trials"][1]["state"] == "failed"
    rows[0]["median_ms"] = 1
    aggregate(target, rows, planned=2, executed=2)
    with pytest.raises(ValueError, match="unexpected timing"):
        rebuild._tables([tmp_path])


def test_crossed_effects_use_only_same_round_samples(tmp_path, profiles):
    t = profiles["revision", "dual-projection", "small"]
    rows = [participant(t, arm, [v]*4, position=i, reference=t.baseline, anchor=8)
            for i, (arm, v) in enumerate(zip(t.configurations, (8, 4, 4, 1), strict=True))]
    data = rebuild._tables([aggregate(tmp_path, rows)])
    assert len(data["comparisons"]) == 3
    assert {effect["effect"]: effect["speedup"] for effect in data["effects"]} == pytest.approx(
        dict(outer_low=2., outer_high=4., local_full=2., local_shared=4., interaction=2.))


def test_author_choices_rebuild_in_axis_order_and_check_the_binding(tmp_path):
    from intentbench.workloads.decomposition import APPLICATION_ARMS, application_options

    t = next(t for t in revision.application_precision() if t.tier == "large")
    # Protocol order is 00, 11, 10, 01. The statistical order is 00, 01, 10, 11.
    rows = []
    for i, (arm, (_, narrow, first), cost) in enumerate(zip(
            t.implementations, APPLICATION_ARMS, (24., 2., 8., 12.), strict=True)):
        row = participant(t, arm, [cost] * 12, position=i, reference=t.baseline, anchor=24.)
        row["metadata"].update(author_program="chunk_gated_delta",
                               author_options=application_options(narrow, first))
        rows.append(row)
    effects = rebuild._tables([aggregate(tmp_path, rows[::-1])])["effects"]
    assert {v["effect"]: v["speedup"] for v in effects} == pytest.approx(dict(
        beta_first_fp32=3., beta_first_bf16=6., bf16_decay_first=2., bf16_beta_first=4.,
        interaction=2.))
    rows[1]["metadata"]["author_options"]["beta_first"] = False
    with pytest.raises(ValueError, match="author choices"):
        rebuild._tables([aggregate(tmp_path, rows)])


def test_tuning_uses_fresh_evaluation_and_retains_search_warnings(tmp_path, profiles):
    t = profiles["revision", "softmax", "small"]
    summary = dict(budget=8, budgeted=["a", "b"], selected="a", first="a",
                   winner="b", searched=2, relative_latency=1.25)
    rows = []
    for phase, names, values, rounds in (("default", [""], [3], 1),
                                         ("enumeration", ["@candidate0", "@candidate1"], [3, 1], 2),
                                         ("evaluation", ["", "@first", "@winner"], [5, 5, 4], 3)):
        for i, (name, value) in enumerate(zip(names, values, strict=True)):
            row = participant(t, "intent:mojo" + name, [value]*rounds, position=i,
                              reference="intent:mojo@winner" if phase == "evaluation" else None,
                              anchor=4 if phase == "evaluation" else None)
            row["metadata"]["phase"] = phase
            row["metadata"]["study"]["tuning"] = summary
            rows.append(row)
    tables = rebuild._tables([aggregate(tmp_path, rows)])
    assert len(tables["comparisons"]) == 2
    assert tables["tuning"][0]["relative_latency"] == 1.25
    assert tables["tuning"][0]["same_runtime_decision"] is None
    summary["selected"] = summary["winner"]
    for row, selected in zip(rows[-3:], ["b", "a", "b"], strict=True):
        row["metadata"]["selection"] = dict(runtime_identity=dict(structures={"family": selected}, row_id=0))
    repeat = rebuild._tables([aggregate(tmp_path, rows)])["tuning"][0]
    assert repeat["same_runtime_decision"] is True
    assert repeat["relative_latency"] == 1.25 and not repeat["within_five_percent"]
    assert not tables["tuning"][0]["within_five_percent"]
    rows[1]["metadata"]["contention"] = {"warn": True}
    assert not rebuild._tables([aggregate(tmp_path, rows)])["comparisons"]

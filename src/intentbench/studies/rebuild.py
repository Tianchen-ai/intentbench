"""Recompute study evidence from CLI aggregates, without loading a compiler or device."""
from collections import Counter, defaultdict
import csv
from html import escape
import io
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

from ..harness.timing import evaluate_round_dispersion, has_contention
from .archive import catalog, complete_gpu
from .matrix import Trial, detected_control
from .revision import WITNESSES


SUITES = ("historical", "product", "revision")
STATES = ("verified", "control_short", "control_detected", "paired", "same_run",
          "single", "single_choice", "held_out", "default_only", "warning", "incomplete", "unavailable", "failed")


def _sources(paths):
    for n, path in enumerate(map(Path, paths), 1):
        manifest = path / "artifact.json"
        if manifest.is_file():
            data = json.loads(manifest.read_text())
            selected = defaultdict(list)
            for item in data["trials"]:
                selected[item["suite"]].append(item["trial"])
            if set(selected) != set(data["results"]) or not set(selected) <= set(SUITES):
                raise ValueError("artifact manifest is missing a study")
            for suite, plan in selected.items():
                relative = f"{suite}/results.json"
                if data["results"][suite]["path"] != relative:
                    raise ValueError("invalid study location in manifest")
                yield path / relative, f"input{n}/{relative}", data, plan
        else:
            yield path / "results.json" if path.is_dir() else path, f"input{n}/results.json", {}, None


def _close(actual, expected):
    return isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-8)


def _median(samples):
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("invalid latency samples")
    return median(samples)


def _latency(row):
    samples = row["samples_ms"]
    value = _median(samples)
    if not _close(row["median_ms"], value):
        raise ValueError("median disagrees with the raw measurements")
    meta = row["metadata"]
    rounds = meta.get("rounds") or []
    if rounds:
        if [r["round"] for r in rounds] != list(range(len(samples))):
            raise ValueError("missing or reordered paired rounds")
        for saved, r in zip(samples, rounds, strict=True):
            measured = _median(r["samples_ms"])
            if (r["method"] != row["method"] or not _close(r["median_ms"], measured)
                    or not _close(saved, measured / meta.get("latency_divisor", 1))):
                raise ValueError("round medians disagree")
    return value


def _clock(row):
    meta = row["metadata"]
    return (row.get("device"), meta.get("device_name"), row.get("scope"), row.get("method"),
            meta.get("cache_policy"), meta.get("latency_divisor", 1), meta.get("timing_boundary"),
            meta.get("measurement_contract"), len(meta.get("rounds") or []))


def _classify(t, rows, manifest):
    controls = t.family == "correctness" and t.name in WITNESSES
    timing = any(r.get("median_ms") is not None or r.get("samples_ms") or
                 r["metadata"].get("rounds") for r in rows)
    if (t.check_only or manifest.get("check_only")) and timing:
        raise ValueError("unexpected timing for a correctness-only trial")
    expected = set(t.implementations or t.configurations or ("intent:" + t.target,))
    reference = t.baseline
    if any(r["status"] in ("environment_missing", "unsupported", "unavailable") for r in rows):
        return "unavailable", []
    if controls and Counter(r["implementation"] for r in rows) != Counter(expected):
        return "incomplete", []
    if t.witness:
        detected = (controls and len(rows) == 1 and detected_control(rows[0], t)
                    and rows[0]["metadata"]["study"].get("control_detected"))
        return ("control_detected" if detected else "failed"), []
    if any(r["status"] != "passed" or r["correctness"] != "passed" for r in rows):
        return "failed", []
    if controls:
        return ("control_short" if len(rows) == 1 else "incomplete"), []
    if any(has_contention(r["metadata"]) for r in rows):
        return "warning", []
    if t.family == "tuning" and timing:
        # Enumeration chose the winner. Only the independent evaluation compares it.
        summary = rows[0]["metadata"]["study"].get("tuning") or {}
        # Earlier summaries combined occupancy and dispersion. Require an
        # arm-level explanation before treating such a warning as advisory.
        if summary.get("contention") and not any(
                (r["metadata"].get("contention") or {}).get("warn") for r in rows):
            return "warning", []
        stage = summary.get("stage")
        if stage in ("default", "evaluation"):
            from .tuning import BUDGET, candidates as schedule_candidates, matched_budget, _context, matches
            original = rows[0]
            selection = original["metadata"]["selection"]
            family, chosen, legal = schedule_candidates(selection)
            if "matched_budget" in summary and summary["matched_budget"] != matched_budget(selection):
                raise ValueError("inconsistent default search budget")
            if (original["metadata"].get("phase") != "default" or
                    original["implementation"] != "intent:" + t.target or
                    summary.get("held_out") != (t.tier == "held_out") or summary["budget"] != BUDGET or
                    summary["decisions"] != selection["decisions"] or
                    not matches(selection["runtime_identity"], family, chosen) or
                    not _close(summary.get("blind_ms"), _latency(original)) or
                    any(row["metadata"]["study"]["tuning"] != summary for row in rows)):
                raise ValueError("inconsistent blind default record")
            if stage == "evaluation":
                if (summary.get("budgeted") != legal or summary.get("selected") != chosen or
                        summary.get("family") != family or summary.get("first") != legal[0] or
                        not summary.get("default_batch_created_at") or
                        bool(summary.get("single_choice")) != (len(legal) == 1) or
                        any(_context(r) != _context(original) for r in rows)):
                    raise ValueError("independent evaluation differs from the frozen search protocol")
        if summary.get("single_choice") or stage == "default" or (summary.get("held_out") and stage != "evaluation"):
            if len(rows) != 1 or rows[0]["metadata"].get("phase") != "default" or summary["searched"]:
                return "incomplete", []
            _latency(rows[0])
            if summary.get("single_choice"):
                return "single_choice", []
            return ("held_out" if summary.get("held_out") else "default_only"), []
        phases = Counter(r["metadata"].get("phase") for r in rows)
        extra = summary.get("matched_arm") == "matched"
        if (not summary.get("winner") or not summary.get("searched")
                or phases != {"default": 1, "enumeration": summary["searched"], "evaluation": 3 + extra}):
            return "incomplete", []
        choices = summary["budgeted"]
        if len(choices) != summary["searched"] or len(choices) > summary["budget"]:
            return "incomplete", []
        candidates = [r for r in rows if r["metadata"].get("phase") == "enumeration"]
        if choices[min(range(len(choices)), key=lambda i: _latency(candidates[i]))] != summary["winner"]:
            raise ValueError("enumeration disagrees with the selected winner")
        rows = [r for r in rows if r["metadata"].get("phase") == "evaluation"]
        if stage == "evaluation":
            arm = "intent:" + t.target
            for i, result in enumerate(candidates):
                if (result["implementation"] != f"{arm}@candidate{i}" or
                        not matches(result["metadata"]["selection"]["runtime_identity"], family, choices[i])):
                    raise ValueError("enumeration does not match the frozen budget")
            replay = {r["implementation"]: r for r in rows}
            fixed = {arm: chosen, arm + "@first": legal[0], arm + "@winner": summary["winner"]}
            matched = None
            if "matched_budget" in summary:
                from .tuning import matched_indices, matched_replay
                indices = matched_indices(choices, chosen, summary["matched_budget"])
                choice, suffix = matched_replay(choices, indices, [_latency(r) for r in candidates],
                                                summary["winner"])
                if (indices != summary.get("matched_indices") or choice != summary.get("matched_winner")
                        or suffix != summary.get("matched_arm")):
                    raise ValueError("matched choice differs from the preselected search subset")
                if extra:
                    matched = choice
                    expected.add(arm + "@matched")
                    fixed[arm + "@matched"] = choice
                if set(replay) != set(fixed):
                    return "incomplete", []
                measured = _latency(replay[arm + "@" + suffix])
                if (not _close(summary.get("matched_ms"), measured) or not _close(
                        summary.get("matched_relative_latency"), _latency(replay[arm]) / measured)):
                    raise ValueError("matched latency differs from the independent evaluation")
            for result in rows:
                identity = result["metadata"]["selection"]["runtime_identity"]
                key = result["implementation"]
                if (key not in fixed or not matches(identity, family, fixed[key]) or
                        (key == arm and identity != selection["runtime_identity"])):
                    raise ValueError("replay decision differs from the locked choices")
            from .tuning import verify_replay
            verify_replay(candidates, replay, arm, choices, summary["winner"], matched)
        reference = "intent:" + t.target + "@winner"
        expected.update(("intent:" + t.target + "@first", reference))
    if reference and (manifest.get("check_reference") or timing or any(r.get("baseline") for r in rows)):
        expected.add(reference)
    if Counter(r["implementation"] for r in rows) != Counter(expected):
        return "incomplete", []
    if not timing:
        if manifest.get("check_only") is False and not t.check_only:
            return "incomplete", []
        return "verified", []
    if any(r.get("median_ms") is None or not r.get("samples_ms") for r in rows):
        return "incomplete", []
    if len({_clock(r) for r in rows}) != 1:
        return "incomplete", []
    values = {r["implementation"]: _latency(r) for r in rows}
    if not reference:
        return "single", []
    anchor = next(r for r in rows if r["implementation"] == reference)
    pairs = []
    rounds = len(anchor["metadata"].get("rounds") or [])
    if rounds != t.measurement.get("paired_rounds", rounds):
        return "incomplete", []
    if t.measurement.get("protocol") == "mojo_native":
        for result in rows:
            for sample in result["metadata"].get("rounds", []):
                pilot = sample.get("pilot_ms", 0)
                if (not math.isfinite(pilot) or pilot <= 0 or len(sample["samples_ms"]) != 7
                        or sample.get("repeat") != min(50, max(1, int(10.0 / pilot)))):
                    raise ValueError("native pilot, repeat count or sample budget does not match")
    for i in range(rounds):
        if sorted(r["metadata"]["rounds"][i]["position"] for r in rows) != list(range(len(rows))):
            raise ValueError("duplicate or missing participant in a measured round")
    for r in rows:
        candidate = r["implementation"]
        if candidate == reference:
            continue
        speedup = values[reference] / values[candidate]
        if (r.get("baseline") != reference or not _close(r.get("speedup"), speedup)
                or not _close(r.get("baseline_ms"), values[reference])):
            raise ValueError("recorded comparison disagrees with the same-run baseline")
        if t.family == "tuning" and candidate == "intent:" + t.target:
            if not _close(summary.get("relative_latency"), 1 / speedup):
                raise ValueError("tuning result disagrees with the independent evaluation")
        ratio = {}
        if rounds >= 2:
            from .replay import paired_ratio
            ratio = paired_ratio(anchor["samples_ms"], r["samples_ms"])
        pairs.append(dict(candidate=candidate, reference=reference, candidate_ms=values[candidate],
                          reference_ms=values[reference], speedup=speedup, rounds=rounds,
                          paired_speedup=ratio.get("speedup"), lo95=ratio.get("lo95"), hi95=ratio.get("hi95")))
    if not pairs:
        return "single", []
    return ("paired" if rounds else "same_run"), pairs


def _native_rows(report, path=()):
    """Keep resources with their actual launch, including independent program steps."""
    for index, step in enumerate(report.get("steps", ())):
        if step.get("op") == "call":
            yield from _native_rows(step, (*path, index))
    records = report.get("native_resources") or ()
    if not records:
        return
    identity = report.get("runtime_identity") or {}
    structures = json.dumps(identity.get("structures", {}), sort_keys=True, separators=(",", ":"))
    winner = report.get("winner_row_id")
    seen = set()
    for item in records:
        rid = item["row_id"]
        if rid in seen:
            raise ValueError("duplicate native launch within one program step")
        seen.add(rid)
        main = rid != "pre_stage"
        selected = main and winner is not None and winner == rid
        observed = item.get("observed") or {}
        requested = item.get("requested") or {}
        if item.get("rejected") and (selected or observed):
            raise ValueError("a rejected launch cannot have device observations or win selection")
        yield dict(step=".".join(map(str, path)), structures=structures, row_id=rid,
                   selected=selected, rejected=item.get("rejected"),
                   unavailable=item.get("unavailable"), inspector=item.get("inspector"),
                   requested_warps=requested.get("num_warps", requested.get("num_worker_warps")),
                   requested_occupancy=requested.get("occupancy"),
                   requested_stages=requested.get("num_stages"),
                   requested_ctas=requested.get("num_ctas"),
                   **{k: observed.get(k) for k in (
                       "warps", "stages", "ctas", "shared_bytes", "registers_per_thread",
                       "triton_n_spills", "static_shared_bytes", "stack_bytes", "local_bytes")})


def _matched_attention(trial, rows):
    """Direct contrasts from the same paired rounds of a validated trial."""
    from .replay import paired_ratio

    arms = {r["implementation"]: r for r in rows}
    auto = "intent:" + trial.target
    generated = arms[auto]["metadata"].get("selection", {}).get("schedule")
    budget = trial.options["schedule_search"]["budget"]
    if not generated or generated.get("budget") != budget or not 1 <= len(generated.get("entries", ())) <= budget:
        raise ValueError("generated attention schedule does not match the declared budget")
    controls = ("triton:joint", "flash:split")
    if any(len(arms[key]["metadata"].get("candidates", ())) != budget for key in controls):
        raise ValueError("handwritten attention candidate count differs from the matched budget")

    population = ("interval" if trial.name == "interval_mass" else
                  "head_count" if trial.tier in ("matched-few-heads", "matched-many-heads") else
                  "main")
    contrasts = [("one_pass", controls[0], auto), ("split", controls[1], auto)]
    if population == "main":
        off, on = auto + "@separate", auto + "@joint"
        a, b = (arms[k]["metadata"].get("selection", {}).get("runtime_identity", {}) for k in (off, on))
        if not a.get("structures") or a.get("row_id") is None or any(
                a.get(k) != b.get(k) for k in ("structures", "row_id", "native")):
            raise ValueError("joint update comparison changed the partition or launch")
        contrasts.append(("joint_update", off, on))
    for comparison, reference, candidate in contrasts:
        ref, gen = arms[reference], arms[candidate]
        paired = paired_ratio(ref["samples_ms"], gen["samples_ms"])
        yield dict(population=population, contrast=comparison, reference=reference,
                   candidate=candidate, reference_ms=ref["median_ms"], candidate_ms=gen["median_ms"],
                   speedup=ref["median_ms"] / gen["median_ms"], rounds=len(ref["samples_ms"]),
                   paired_speedup=paired["speedup"], lo95=paired["lo95"], hi95=paired["hi95"],
                   search_budget=budget if candidate == auto else None,
                   generated_choices=len(generated["entries"]) if candidate == auto else None,
                   generated_cached=generated.get("cached") if candidate == auto else None)


def _tables(paths, inventory=False, submission=None):
    if inventory or submission is not None:
        from .inventory import Inventory
        inventory = Inventory()
    sources, trials, participants, pairs, effects, tuning = [], [], [], [], [], []
    resources = []
    panel_work = []
    issue_work = []
    segment_rows = []
    record_rows = []
    projection_rows = []
    attention = []
    matched_tuning = []
    assigned = set()
    recorded_mode = False
    records = {x.key: x for x in catalog()}
    main = complete_gpu(records.values())
    for path, label, manifest, expected in _sources(paths):
        data = json.loads(path.read_text())
        command = data.get("command") or {}
        suite = command.get("suite")
        if suite not in SUITES:
            raise ValueError(f"{label} must be a CLI study aggregate")
        # Older standalone aggregates omit the run mode. Keep them readable
        # without assuming that missing timing constitutes a measurement.
        manifest = dict(manifest)
        for key in ("check_only", "check_reference"):
            if key in command:
                recorded_mode = True
                if not isinstance(command[key], bool) or (key in manifest and manifest[key] is not command[key]):
                    raise ValueError(f"inconsistent study mode for {key}")
                manifest[key] = command[key]
        grouped = defaultdict(list)
        registered = {}
        positions = {}
        for index, row in enumerate(data["results"]):
            positions[id(row)] = index
            study = row["metadata"]["study"]
            raw = study["trial"]
            t = Trial(**raw)
            if study["suite"] != suite or t.workload != row["workload"]:
                raise ValueError("inconsistent trial provenance")
            if raw != registered.setdefault(t.path, raw):
                raise ValueError("conflicting definitions for one coordinate")
            grouped[t.path].append(row)
        if not grouped or len(grouped) != command["executed"] or len(grouped) > command["planned"]:
            raise ValueError("inconsistent study completion counts")
        if expected is not None and (len(expected) != command["planned"]
                                     or list(registered.values()) != expected[:len(grouped)]):
            raise ValueError("artifact results differ from the selected plan")
        sources.append(dict(source=label, suite=suite, planned=command["planned"], executed=len(grouped),
                            pending=command["planned"] - len(grouped), check_only=manifest.get("check_only"),
                            check_reference=manifest.get("check_reference")))
        for coordinate, rows in grouped.items():
            t = Trial(**registered[coordinate])
            meta = rows[0]["metadata"]
            machine = t.device_model or manifest.get("model") or meta.get("device_name") or rows[0]["device"]
            key = (suite, machine, coordinate)
            if key in assigned:
                raise ValueError("duplicate study coordinate; rebuild separate runs independently")
            assigned.add(key)
            if suite == "historical" and (not t.records or any(k not in records for k in t.records)):
                raise ValueError("unknown historical source key")
            if suite == "historical" and any(
                    records[k].device != machine or records[k].target != t.target for k in t.records):
                raise ValueError("inconsistent historical target")
            group = t.family
            if suite == "historical" and t.family == "gpu":
                entry = records[t.records[0]]
                group = ("gpu/" if entry.task in main else "supplementary/") + entry.corpus
            if t.family == "passes":
                group += "/" + t.name
            active = [r for r in rows if r["status"] in ("passed", "numerical_failed")]
            if len({(r["case"], r["metadata"].get("seed")) for r in active}) > 1:
                raise ValueError("different inputs in one comparison")
            if t.seed is not None and any(r["metadata"].get("seed") != t.seed for r in active):
                raise ValueError("trial seed differs from the declared seed")
            state, comparisons = _classify(t, rows, manifest)
            # Recompute from whole-call samples, including for older logs
            # whose paired timer only evaluated IQR. Preserve prior warnings,
            # failed trials, missing arms and checks of recorded medians.
            drift = [evaluate_round_dispersion(
                [item["samples_ms"] for item in (r["metadata"].get("rounds") or [])]
            ) for r in rows]
            if inventory:
                inventory.record(suite, t, rows, label, machine, state, comparisons)
            first = next((r for r in rows if r["metadata"].get("phase") == "evaluation"), rows[0])
            meta = first["metadata"]
            info = dict(source=label, suite=suite, group=group, device=machine, name=t.name,
                        target=t.target, tier=t.tier, case=first["case"], seed=meta.get("seed"),
                        protocol=t.measurement.get("protocol"), boundary=meta.get("timing_boundary"),
                        contract=meta.get("measurement_contract"), divisor=meta.get("latency_divisor", 1),
                        scope=first.get("scope"), method=first.get("method"), cache=meta.get("cache_policy"),
                        records="|".join(t.records), state=state)
            trials.append(dict(**info, participants=len(rows), pairs=len(comparisons)))
            for r, diagnostic in zip(rows, drift, strict=True):
                for native in _native_rows(r["metadata"].get("selection") or {}):
                    resources.append(dict(**info, implementation=r["implementation"],
                                          phase=r["metadata"].get("phase"),
                                          result_index=positions[id(r)], **native))
                source = r["metadata"]["study"].get("record", "")
                if Path(source).is_absolute() or ".." in Path(source).parts:
                    raise ValueError("case path must be relative to the study")
                participants.append(dict(**info, implementation=r["implementation"],
                    phase=r["metadata"].get("phase", ""), status=r["status"], correctness=r["correctness"],
                    stage=r.get("stage"), median_ms=r.get("median_ms"), record=source, result_index=positions[id(r)],
                    warning=diagnostic["warn"] or (r["metadata"].get("contention") or {}).get("warn"),
                    round_drift_warn=diagnostic["warn"],
                    round_drift_ms=diagnostic.get("abs_drift"),
                    relative_round_drift=diagnostic["rel_drift"] if len(diagnostic["medians"]) > 1 else None))
            pairs.extend(dict(**info, **p) for p in comparisons)
            if (state == "paired" and t.family == "generalization" and t.tier.startswith("matched-")
                    and t.baseline == "flash:split"):
                attention.extend(dict(**info, **p) for p in _matched_attention(t, rows))
            if t.family == "tuning" and meta["study"].get("tuning"):
                summary = meta["study"]["tuning"]
                details = {k: summary.get(k) for k in (
                    "stage", "held_out", "blind_ms", "default_batch_created_at",
                    "budget", "searched", "first", "selected", "winner", "default_run_wall_s",
                    "search_run_wall_s", "evaluation_run_wall_s")}
                ratio = next((1/p["speedup"] for p in comparisons if p["candidate"] == "intent:" + t.target), None)
                from .tuning import replay_agreement
                tuning.append(dict(**info, **details, relative_latency=ratio,
                                   same_runtime_decision=replay_agreement(rows, t.target),
                                   replay_default_ms=summary.get("default_ms") if ratio else None,
                                   replay_winner_ms=summary.get("winner_ms") if ratio else None,
                                   within_five_percent=ratio <= 1.05 if ratio else None))
                if "matched_budget" in summary:
                    candidate = summary.get("matched_relative_latency") if ratio else None
                    matched_tuning.append((tuning[-1], dict(
                        matched_budget=summary["matched_budget"], matched_indices=summary.get("matched_indices"),
                        matched_winner=summary.get("matched_winner"), matched_arm=summary.get("matched_arm"),
                        matched_ms=summary.get("matched_ms") if ratio else None,
                        matched_relative_latency=candidate,
                        matched_within_five_percent=candidate <= 1.05 if candidate else None)))
            if t.family == "attribution" and t.name == "grouped-panels" and state in ("paired", "warning"):
                from .mechanisms import grouped_panel_work
                panel_work.extend(dict(**info, **arm) for arm in grouped_panel_work(t, rows))
            if t.family == "attribution" and t.name == "matrix-issues" and state in ("paired", "warning"):
                from .mechanisms import matrix_issue_work
                issue_work.extend(dict(**info, **arm) for arm in matrix_issue_work(t, rows))
            if t.options.get("record_product_work") and state in ("paired", "warning"):
                from .records import record_work
                record_rows.extend(dict(**info, **arm) for arm in record_work(t, rows))
            if t.options.get("record_projection_work") and state in ("paired", "warning"):
                from .projections import projection_work
                projection_rows.extend(dict(**info, **arm) for arm in projection_work(t, rows))
            if t.options.get("record_segment_work") and state in ("paired", "warning"):
                from .mechanisms import segment_work
                segment_rows.extend(dict(**info, **arm) for arm in segment_work(t, rows))
            if state == "paired" and t.family == "attribution":
                from .mechanisms import crossed_arms, crossed_effects
                if crossed_arms(t) is None:
                    continue
                estimates = crossed_effects(t, rows)
                if not estimates:
                    raise ValueError("incomplete factorial comparison")
                for effect, estimate in estimates.items():
                    if isinstance(estimate, dict):
                        effects.append(dict(**info, effect=effect, arms="|".join(estimates["arms"]), **estimate))
    groups = []
    keys = ("suite", "group", "device", "target")
    for key, members in _group(trials, keys):
        counts = Counter(t["state"] for t in members)
        groups.append(dict(**key, trials=len(members), **{s: counts[s] for s in STATES},
                           valid_pairs=sum(t["pairs"] for t in members)))
    statistics = []
    for key, members in _group(pairs, keys + (
            "protocol", "method", "scope", "cache", "boundary", "contract", "divisor",
            "candidate", "reference", "rounds")):
        ratios = [p["speedup"] for p in members]
        statistics.append(dict(**key, pairs=len(ratios), observed_geomean=geometric_mean(ratios),
                               median=median(ratios), minimum=min(ratios), maximum=max(ratios)))
    if not recorded_mode:
        # Keep reports made solely from earlier aggregates reproducible.
        for source in sources:
            del source["check_only"], source["check_reference"]
    tables = dict(sources=sources, participants=participants, trials=trials, comparisons=pairs,
                  effects=effects, tuning=tuning, groups=groups, statistics=statistics)
    if matched_tuning:
        # Preserve the original export format for existing three-arm studies.
        for row in tuning:
            row.update(dict.fromkeys(matched_tuning[0][1]))
        for row, details in matched_tuning:
            row.update(details)
    if resources:
        tables["native_resources"] = resources
    if panel_work:
        tables["grouped_panel_work"] = panel_work
    if issue_work:
        tables["matrix_issue_work"] = issue_work
    if segment_rows:
        tables["segment_work"] = segment_rows
    if record_rows:
        tables["record_work"] = record_rows
    if projection_rows:
        tables["projection_work"] = projection_rows
    if attention:
        tables["matched_attention"] = attention
    if inventory:
        from .accounting import product_tables, submission_tables
        tables["inventory"] = list(inventory.rows())
        tables.update(product_tables(inventory))
        if submission is not None:
            tables.update(submission_tables(inventory, submission))
    return tables


def _group(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    for key, members in groups.items():
        yield dict(zip(fields, key)), members


def _chart(trials):
    suites = [s for s in SUITES if any(t["suite"] == s for t in trials)]
    colors = {"Verified": "#14866d", "Control": "#5573a6", "Timed": "#17395c", "Review": "#b44c31"}
    height = 105 + len(suites) * 46
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" width="760" height="{height}">',
           '<title>Recorded trial outcomes</title><rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#1e3450">',
           '<text x="20" y="28" font-size="18" font-weight="bold">Recorded trial outcomes</text>']
    for i, (caption, color) in enumerate(colors.items()):
        x = 20 + 168*i
        svg += [f'<rect x="{x}" y="44" width="12" height="12" fill="{color}"/>',
                f'<text x="{x+20}" y="55">{caption}</text>']
    for i, suite in enumerate(suites):
        states = Counter(t["state"] for t in trials if t["suite"] == suite)
        counts = [states["verified"], states["control_short"] + states["control_detected"],
                  states["paired"] + states["same_run"]]
        total = sum(states.values())
        counts.append(total-sum(counts))
        y = 78 + i*46
        svg.append(f'<text x="20" y="{y+16}">{escape(suite)}</text>')
        x = 128.
        for (caption, color), count in zip(colors.items(), counts):
            width = count * 450 / total
            svg.append(f'<rect x="{x:.3f}" y="{y}" width="{width:.3f}" height="22" fill="{color}">'
                       f'<title>{caption} {count}</title></rect>')
            x += width
        svg.append(f'<text x="594" y="{y+16}">{total} trials, {counts[-1]} review</text>')
    return "\n".join(svg + ["</g></svg>"]) + "\n"


def _ratios(groups):
    """Show all valid groups, including slowdowns, on a logarithmic scale."""
    labels = [f'{g["suite"]} / {g["group"]}  ·  {g["device"]}  ·  {g["method"]}  ·  '
              f'{g["candidate"]} vs {g["reference"]}' for g in groups]
    left = 40 + 8 * max(map(len, labels))
    center = left + 156
    width, height = left + 490, 104 + 28 * len(groups)
    limit = max(1, max(abs(math.log2(g["observed_geomean"])) for g in groups))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}">',
           '<title>Speedup within each measured comparison group</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#1e3450">',
           '<text x="20" y="28" font-size="18" font-weight="bold">Observed speedup</text>',
           '<text x="20" y="52">Geometric mean of reference / candidate latency, log scale</text>',
           f'<text x="{center}" y="58" text-anchor="middle">1×</text>',
           f'<path d="M{center} 66 V{height-20}" stroke="#667788"/>']
    for i, (label, g) in enumerate(zip(labels, groups, strict=True)):
        value, y = g["observed_geomean"], 82 + i * 28
        x = center + 144 * math.log2(value) / limit
        color = "#14866d" if value >= 1.0 else "#b44c31"
        svg.extend([f'<text x="20" y="{y+5}" font-family="monospace" font-size="12">{escape(label)}</text>',
                    f'<path d="M{center} {y} H{x:.3f}" stroke="{color}" stroke-width="3"/>',
                    f'<circle cx="{x:.3f}" cy="{y}" r="5" fill="{color}"/>',
                    f'<text x="{left+330}" y="{y+5}">{value:.3g}×  (n={g["pairs"]})</text>'])
    return "\n".join(svg + ["</g></svg>"]) + "\n"


def rebuild(inputs, output, verify=False, inventory=False, submission=None):
    """Derive deterministic files from the selected raw runs and optionally compare an existing export."""
    tables = _tables(inputs, inventory, submission)
    files = {"outcomes.svg": _chart(tables["trials"])}
    if tables["statistics"]:
        files["speedups.svg"] = _ratios(tables["statistics"])
    for name, rows in tables.items():
        if not rows:
            continue
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        files[name + ".csv"] = stream.getvalue()
    output = Path(output)
    if verify:
        if {p.name for p in output.iterdir()} != set(files):
            raise ValueError("missing or stale rebuilt files")
        for name, text in files.items():
            if (output / name).read_text() != text:
                raise ValueError("recomputed table or figure differs: " + name)
    else:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError("choose a fresh directory for rebuilt evidence")
        for name, text in files.items():
            (output / name).write_text(text)
    return sorted(files)

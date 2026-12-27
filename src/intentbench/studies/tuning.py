"""Compare the default execution decision with a budgeted enumeration.

All phases are ordinary Bench workloads. The exploratory measurements choose
a configuration. Only the fresh paired evaluation measures its advantage.
"""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter

from ..results import record
from ..harness.timing import has_contention
from ..service import run
from ..workloads.schedules import SIZES, TARGETS, TIERS, cases
from .matrix import Trial


BUDGET = 8
DEFAULT_LIMIT = 4


def trials():
    for name in SIZES:
        for target in TARGETS:
            for tier, case in zip(TIERS, cases(name), strict=True):
                yield Trial("tuning", name, "schedules/" + name, case.name, target, tier,
                            seed=2171, options={"record_candidates": True},
                            measurement={"cache": "flush" if target in ("triton", "cutile") else "warm"})


def candidates(report, budget=BUDGET):
    """Keep original order. Include first and default before spacing the rest.

    Only the top-level execution choice varies. Descendant decisions are
    re-evaluated normally for each parent. No measured time enters this step.
    """
    if budget < 2:
        raise ValueError("a comparison needs room for both first and default")
    if "model_decisions" in report:
        return _complete_candidates(report, budget)
    for decision in report["decisions"]:
        family, selected = decision["family"], decision["structure"]
        proposals = [r for r in report["candidates"] if r["family"] == family]
        legal = [r["candidate"] for r in proposals if not r["eliminated"]]
        if not legal:
            continue
        if selected not in legal or len(legal) != len(set(legal)):
            raise ValueError(f"inconsistent candidate report for {family}")
        if len(legal) <= budget:
            return family, selected, legal
        chosen = {legal[0], selected}
        remaining = [x for x in legal if x not in chosen]
        slots = budget - len(chosen)
        for i in range(slots):
            chosen.add(remaining[((i+1) * len(remaining) - 1) // slots])
        return family, selected, [x for x in legal if x in chosen]
    raise ValueError("the installed compiler reported no selectable execution decision")


def _complete_candidates(report, budget):
    """One slot buys one executable pair. Never nest a native autotune.

    Compare the first proposal, model and locked default. Spread remaining
    trials over legal structures, then include distinct issued rows on a
    short list. Candidate timing never enters this order.
    """
    model = dict(report, decisions=report["model_decisions"])
    del model["model_decisions"]
    family, predicted, _ = candidates(model, budget)
    identity = report["runtime_identity"]
    actual = identity["structures"].get(family)
    legal = [r["candidate"] for r in report["candidates"]
             if r["family"] == family and not r["eliminated"]]
    selected = dict(structure=actual, row_id=identity["row_id"])
    if actual not in legal or type(selected["row_id"]) is not int or selected["row_id"] < 0:
        raise ValueError("locked schedule is not a legal proposal")
    entries = report.get("schedule", {}).get("entries", [])
    rejected = {(e["structure"], e["row_id"]) for e in entries if "rejected" in e}
    available = [name for name in legal if (name, 0) not in rejected]
    def first(name):
        return dict(structure=name, row_id=0)
    options = []
    def add(choice):
        if choice not in options and len(options) < budget:
            options.append(choice)
    if available:
        add(first(available[0]))
    add(selected)
    if predicted in available:
        add(first(predicted))
    remaining = [s for s in available if first(s) not in options]
    slots = min(len(remaining), budget - len(options))
    for i in range(slots):
        add(first(remaining[((i + 1) * len(remaining) - 1) // slots]))
    for entry in entries:
        if not entry.get("rejected") and entry["structure"] in legal:
            add(dict(structure=entry["structure"], row_id=entry["row_id"]))
    for launch in report.get("trials_us", ()):
        if launch["samples"]:
            add(dict(structure=actual, row_id=launch["row_id"]))
    return family, selected, options


def matched_budget(report):
    """Use the bound policy, including a smaller cap on CPU grain trials."""
    policy = report.get("schedule") or {}
    budget = policy.get("budget", DEFAULT_LIMIT)
    if ("model_decisions" not in report or type(budget) is not int or
            not 2 <= budget <= DEFAULT_LIMIT or len(policy.get("entries", ())) > budget):
        raise ValueError("the default schedule has a different search budget")
    return budget


def matched_indices(choices, selected, budget):
    """Choose a nested comparison before observing any search time."""
    keep = {0, choices.index(selected)}
    remaining = [i for i in range(len(choices)) if i not in keep]
    slots = min(len(remaining), budget - len(keep))
    for i in range(slots):
        keep.add(remaining[((i + 1) * len(remaining) - 1) // slots])
    return sorted(keep)


def matched_replay(choices, indices, times, winner):
    """Reuse a fixed replay when possible. Never compare the default to itself."""
    choice = choices[min(indices, key=times.__getitem__)]
    suffix = "winner" if choice == winner else "first" if choice == choices[0] else "matched"
    return choice, suffix


def matches(identity, family, choice):
    if isinstance(choice, dict):
        return (identity["structures"].get(family) == choice["structure"] and
                identity.get("row_id") == choice["row_id"])
    return identity["structures"].get(family) == choice


def _invocation(request, directory, arms, baseline, configurations, *, rounds):
    options = dict(request.environment.options, record_candidates=(directory == "default"))
    env = replace(request.environment, options=options)
    current = replace(request, implementations=tuple(arms), baseline=baseline, environment=env,
                      measurement=replace(request.measurement, paired_rounds=rounds),
                      configurations=configurations, output=request.output / directory)
    started = perf_counter()
    rows = [record(row) for row in run(current).results]
    elapsed = perf_counter() - started
    for row in rows:
        row.setdefault("metadata", {})["phase"] = directory
    ok = (len(rows) == len(arms) and {r["implementation"] for r in rows} == set(arms)
          and all(r["status"] == r["correctness"] == "passed" and r.get("median_ms", 0)
                  and (not baseline or r.get("speedup")) for r in rows))
    return rows, elapsed, ok


def _fixed(family, candidate):
    node = family.partition("::")[0].rsplit("/", 1)[-1]
    if isinstance(candidate, dict):
        return {"nodes": {node: {"decisions": {family: {"candidate": candidate["structure"]}}}},
                "tuning": {"fixed": {"row_id": candidate["row_id"]}}}
    return {"nodes": {node: {"decisions": {family: {"candidate": candidate}}}}}


def load_defaults(source, trials):
    """Validate the entire selected batch before starting any enumeration."""
    from .rebuild import _latency

    root = Path(source)
    data = json.loads((root / "results.json").read_text())
    command = data["command"]
    if (command["suite"] != "revision" or command.get("check_only") or
            command["planned"] != command["executed"] or len(data["results"]) != command["planned"]):
        raise ValueError("expected a complete timed default batch")
    index = {}
    for row in data["results"]:
        meta = row["metadata"]
        study = meta["study"]
        trial = Trial(**study["trial"])
        summary = study.get("tuning", {})
        if "matched_budget" in summary and matched_budget(meta["selection"]) != summary["matched_budget"]:
            raise ValueError("the default search budget was changed")
        if (trial.path in index or study["suite"] != "revision" or trial.family != "tuning" or
                meta.get("phase") != "default" or summary.get("stage") != "default" or
                row["implementation"] != "intent:" + trial.target or row.get("baseline") or
                row["status"] != "passed" or row["correctness"] != "passed" or
                summary.get("searched") != 0 or summary.get("budget") != BUDGET or
                summary.get("blind_ms") != _latency(row)):
            raise ValueError("invalid or duplicate blind default result")
        index[trial.path] = row
    verified = {}
    for t in trials:
        row = index.get(t.path)
        if row is None or row["metadata"]["study"]["trial"] != json.loads(json.dumps(asdict(t))):
            raise ValueError(f"missing or changed default trial {t.path}")
        meta = row["metadata"]
        summary = meta["study"]["tuning"]
        family, selected, _ = candidates(meta["selection"])
        identity = meta["selection"]["runtime_identity"]
        if (row["workload"] != t.workload or row["case"] != t.case or meta["seed"] != t.seed or
                summary["decisions"] != meta["selection"]["decisions"] or
                not matches(identity, family, selected) or
                summary["held_out"] != (t.tier == "held_out")):
            raise ValueError(f"default identity does not match {t.path}")
        raw = root / "cases" / t.path / "default" / "results.json"
        saved = json.loads(raw.read_text())["results"]
        original = deepcopy(row)
        del original["metadata"]["study"], original["metadata"]["phase"]
        if saved != [original]:
            raise ValueError(f"default differs from original worker result for {t.path}")
        verified[t.path] = (row, raw, data["created_at"])
    return verified


def _context(row):
    meta = row["metadata"]
    return (row["workload"], row["case"], row["device"], row["scope"], row["method"],
            *(meta.get(k) for k in ("seed", "machine", "platform", "threads", "device_name",
                                     "torch_version", "cache_policy", "measurement_contract",
                                     "timing_boundary", "author_program")))


def _schedule(row):
    # Forced vs automatic describes how a row was reached, not its launch.
    identity = (row["metadata"].get("selection") or {}).get("runtime_identity")
    if not identity or not identity.get("structures") or identity.get("row_id") is None:
        return None
    return {key: value for key, value in identity.items() if key != "row_selection"}


def verify_replay(search, replay, label, choices, winner, matched=None):
    """A fixed outer choice alone cannot establish the physical schedule."""
    records = {r["implementation"]: _schedule(r) for r in search}
    fixed = {"first": choices[0], "winner": winner}
    if matched is not None:
        fixed["matched"] = matched
    for name, choice in fixed.items():
        key = f"{label}@{name}"
        candidate = records.get(f"{label}@candidate{choices.index(choice)}")
        if candidate is None or key not in replay or _schedule(replay[key]) != candidate:
            raise ValueError(f"replay decision changed the enumerated {name} schedule")


def replay_agreement(rows, target):
    arms = {r["implementation"]: _schedule(r) for r in rows
            if r["metadata"].get("phase") == "evaluation"}
    label = "intent:" + target
    default, winner = arms.get(label), arms.get(label + "@winner")
    if default is None or winner is None:
        return None
    return default == winner


def evaluate(trial, request, *, default_only=False, locked=None):
    default = "intent:" + trial.target
    if locked is None:
        rows, wall, ok = _invocation(request, "default", [default], None, {}, rounds=0)
        summary = {"budget": BUDGET, "default_run_wall_s": wall, "held_out": trial.tier == "held_out"}
        if not ok:
            return rows, summary, False
        report = rows[0]["metadata"]["selection"]
        if default_only or summary["held_out"]:
            # Nothing in this invocation enumerates or forces a candidate.
            if "model_decisions" in report:
                summary["matched_budget"] = matched_budget(report)
            summary.update(stage="default", decisions=report["decisions"], searched=0,
                           blind_ms=rows[0]["median_ms"])
            return rows, summary, True
    else:
        if default_only:
            raise ValueError("choose one tuning stage")
        default_row, source, created = locked
        directory = request.output / "default"
        directory.mkdir(parents=True, exist_ok=False)
        copyfile(source, directory / "results.json")
        rows = [deepcopy(default_row)]
        report = rows[0]["metadata"]["selection"]
        summary = dict(rows[0]["metadata"]["study"]["tuning"],
                       stage="evaluation", default_batch_created_at=created)
    family, selected, legal = candidates(report)
    summary.update(family=family, selected=selected, first=legal[0], budgeted=legal)
    if len(legal) == 1:
        summary.update(searched=0, single_choice=True)
        return rows, summary, True
    if "matched_budget" in summary:
        if summary["matched_budget"] != matched_budget(report):
            raise ValueError("the locked default uses a different matched budget")
        summary["matched_indices"] = matched_indices(legal, selected, summary["matched_budget"])
    labels = {f"{default}@candidate{i}": value for i, value in enumerate(legal)}
    configs = {label: _fixed(family, value) for label, value in labels.items()}
    search, elapsed, ok = _invocation(request, "enumeration", labels, next(iter(labels)),
                                      configs, rounds=2)
    rows.extend(search)
    summary.update(search_run_wall_s=elapsed, searched=len(labels))
    if not ok:
        return rows, summary, False
    for row in search:
        identity = row["metadata"]["selection"]["runtime_identity"]
        if not matches(identity, family, labels[row["implementation"]]):
            raise ValueError("the measured compiler decision differs from the requested candidate")
    if locked is not None and any(_context(r) != _context(rows[0]) for r in search):
        raise ValueError("device, timing contract or inputs changed after the blind default")
    winner = labels[min(search, key=lambda row: row["median_ms"])["implementation"]]
    first, best = default + "@first", default + "@winner"
    configs = {first: _fixed(family, legal[0]), best: _fixed(family, winner)}
    matched = None
    if "matched_indices" in summary:
        times = {r["implementation"]: r["median_ms"] for r in search}
        choice, suffix = matched_replay(legal, summary["matched_indices"],
                                        [times[k] for k in labels], winner)
        summary.update(matched_winner=choice, matched_arm=suffix)
        if suffix == "matched":
            matched = choice
            configs[default + "@matched"] = _fixed(family, choice)
    replay, seconds, ok = _invocation(request, "evaluation", [default, *configs],
                                      best, configs, rounds=3)
    rows.extend(replay)
    summary.update(winner=winner, evaluation_run_wall_s=seconds)
    if not ok:
        return rows, summary, False
    by_name = {r["implementation"]: r for r in replay}
    for key, expected in ((default, selected), (first, legal[0]), (best, winner)):
        identity = by_name[key]["metadata"]["selection"]["runtime_identity"]
        if not matches(identity, family, expected):
            raise ValueError("configuration changed during independent evaluation")
    if locked is not None:
        if any(_context(r) != _context(rows[0]) for r in replay):
            raise ValueError("device, timing contract or inputs changed after the blind default")
        if by_name[default]["metadata"]["selection"]["runtime_identity"] != report["runtime_identity"]:
            raise ValueError("default runtime decision changed after the blind default")
        verify_replay(search, by_name, default, legal, winner, matched)
    delay = {key: r["median_ms"] for key, r in by_name.items()}
    warning = any(has_contention(r["metadata"]) for r in rows)
    if "matched_arm" in summary:
        matched_time = delay[default + "@" + summary["matched_arm"]]
        summary["matched_ms"] = matched_time
        summary["matched_relative_latency"] = delay[default] / matched_time
    summary.update(default_ms=delay[default], first_ms=delay[first], winner_ms=delay[best],
                   relative_latency=delay[default] / delay[best], contention=warning,
                   within_five_percent=delay[default] <= 1.05 * delay[best] if not warning else None)
    # The enumeration wall clock includes independent benchmark workers.
    # Only the cold-start experiment measures an incremental tuning cost.
    return rows, summary, True

"""Equal-budget controls for schedule ranking on the five startup workloads."""
import argparse
import json
import math
import os
import random
import tempfile
from pathlib import Path
from statistics import geometric_mean, median

from ..harness.timing import tuning_window
from ..intent_examples import load_intent_examples
from ..workloads import schedules
from . import startup


# Draw the controls from legal pairs alone, before launching any candidate.
# The same permutations supply the one-choice and small-budget controls.
SEEDS = (2203, 6101, 9119)


def key(pair):
    return pair["structure"], pair["row_id"]


def draws(pool, cap):
    """Uniform sampling without replacement within each independent draw."""
    ids = sorted(map(key, pool))
    if cap < 1 or not ids or len(set(ids)) != len(ids):
        raise ValueError("expected a nonempty set of distinct schedule pairs")
    return {str(seed): [dict(structure=name, row_id=i)
                        for name, i in random.Random(seed).sample(ids, min(cap, len(ids)))]
            for seed in SEEDS}


def population(kernel, args, prepared):
    """Observe the public lowering for every legal top-level structure.

    Derive its native launch rows separately. Keep dependent choices bound
    by the usual compiler on every arm. No target timing is used here.
    """
    family = prepared.family
    node = family.partition("::")[0].rsplit("/", 1)[-1]
    after = "kir@canonical" if prepared.batch_shapes else None
    pool = []
    with kernel.compilation_target(*args) as compiler:
        _, trace = compiler.compile(kernel.root, exit=kernel.backend, after=after, explain=True)
        legal = [e["details"]["candidate"] for e in trace["events"]
                 if e["action"] == "candidate" and e["family"] == family
                 and not e["details"]["eliminated"]]
        ranked = {item["candidate"] for group in trace["alternatives"]
                  if group["family"] == family for item in group["ranked"]}
        if len(set(legal)) != len(legal) or set(legal) != ranked:
            raise ValueError("the legal proposals and the tunable structure set differ")
        for name in legal:
            options = {"nodes": {node: {"decisions": {family: {"candidate": name}}}}}
            with compiler.derive(options) as forced:
                payload = json.loads(forced.compile(kernel.root, exit=kernel.backend, after=after))
            for i, row in enumerate(payload["rows"]):
                pool.append(dict(structure=name, row_id=row.get("id", i)))
    return pool


def strategies(pool, cap):
    choices = draws(pool, cap)
    rows = {"first": {"fixed": pool[0]}, "model": False, "default": None,
            "guided": {"budget": cap}, "expanded": {"budget": 8}}
    for seed, sample in choices.items():
        rows["single-" + seed] = {"fixed": sample[0]}
        rows["uniform-" + seed] = {"candidates": sample}
    return rows


def choose(call, family, device):
    call.compile()
    metadata = {}
    if getattr(call, "budget", 1) > 1:
        with tuning_window(device, metadata):
            call.tune()
    call.execute()
    startup.synchronize(device)
    report = call.tuning_report()
    identity = report["runtime_identity"]
    pair = dict(structure=identity["structures"][family], row_id=identity["row_id"])
    schedule = report.get("schedule", {})
    if schedule.get("cached") or any("rejected" in r for r in schedule.get("entries", ())):
        raise ValueError("each search requires fresh trials of executable pairs")
    entries = schedule.get("entries", [pair])
    return dict(pair=pair, selection={"runtime_identity": identity}, entries=entries,
                metadata=metadata), call.result()


def validate_plan(pool, cap, policies):
    plan = strategies(pool, cap)
    if set(plan) != set(policies):
        raise ValueError("incomplete ranking study")
    legal = set(map(key, pool))
    for label, setting in plan.items():
        row = policies[label]
        winner = key(row["pair"])
        entries = list(map(key, row["entries"]))
        if (winner not in entries or len(set(entries)) != len(entries)
                or not set(entries).issubset(legal)):
            raise ValueError(f"invalid membership for {label}")
        if setting and "fixed" in setting:
            if entries != [key(setting["fixed"])]:
                raise ValueError(f"wrong fixed choice for {label}")
        elif setting and "candidates" in setting:
            if entries != list(map(key, setting["candidates"])):
                raise ValueError(f"the independent draw changed for {label}")
        else:
            limit = 1 if label == "model" else 8 if label == "expanded" else cap
            if len(entries) > limit:
                raise ValueError(f"trial budget exceeded for {label}")
            if label == "guided" and len(entries) != min(len(pool), cap):
                raise ValueError("guided and uniform search used unequal budgets")
        if len(entries) > 1:
            for entry in row["entries"]:
                values = entry.get("samples_us")
                if not values or any(not math.isfinite(v) or v <= 0 for v in values):
                    raise ValueError(f"unmeasured candidate for {label}")


def summarize(data):
    policies = data["policies"]
    validate_plan(data["pool"], data["budget"], policies)
    records = data["replay"]
    if {r["replay"] for r in policies.values()} != set(range(len(records))):
        raise ValueError("missing replay")
    times = {}
    for name, row in policies.items():
        replay = records[row["replay"]]
        if replay["contended"]:
            raise ValueError("a replay had a contention warning")
        identity = startup._identity(row)
        choice = identity["structures"].get(data["family"]), identity["row_id"]
        if (identity != startup._identity(replay) or row["pair"] != replay["pair"]
                or choice != key(row["pair"])):
            raise ValueError("the replayed configuration changed")
        values = startup._replay(replay)
        if set(values) != set(range(5)):
            raise ValueError("expected five complete paired rounds")
        times[name] = median(values.values())
    direct = [times["single-" + str(s)] for s in SEEDS]
    searches = [times["uniform-" + str(s)] for s in SEEDS]
    return dict(target=data["target"], program=data["program"], case=data["case"],
                pairs=len(data["pool"]), budget=data["budget"],
                guided_attempts=len(policies["guided"]["entries"]),
                default_attempts=len(policies["default"]["entries"]),
                expanded_attempts=len(policies["expanded"]["entries"]),
                single_over_model=geometric_mean(direct) / times["model"],
                uniform_over_guided=geometric_mean(searches) / times["guided"],
                uniform_over_default=geometric_mean(searches) / times["default"],
                first_over_model=times["first"] / times["model"],
                model_over_default=times["model"] / times["default"],
                default_over_expanded=times["default"] / times["expanded"],
                guided_wins=sum(t > times["guided"] for t in searches),
                guided_ties=sum(t == times["guided"] for t in searches),
                times_ms=times)


def study(target, name):
    import intentdsl as I

    task, case, args, reference, device = startup.inputs(target, name)
    author = getattr(load_intent_examples(), name)
    default = I.jit(author, backend=target)
    prepared = default.prepare(*args)
    family, cap = prepared.family, prepared.budget
    pool = population(default, args, prepared)
    plan = strategies(pool, cap)
    policies = {}
    replay = []
    for label, setting in plan.items():
        call = prepared if label == "default" else I.jit(
            author, backend=target, tuning=setting).prepare(*args)
        row, y = choose(call, family, device)
        row["max_error"] = startup.check(y, task, reference)
        for index, old in enumerate(replay):
            if startup._identity(row) == startup._identity(old):
                break
        else:
            index = len(replay)
            replay.append(dict(pair=row["pair"], selection=row["selection"]))
        row["replay"] = index
        policies[label] = row
    validate_plan(pool, cap, policies)
    if len(replay) < 2:
        raise ValueError("only one distinct choice was selected")
    startup.replay(target, name, replay)
    return dict(program=name, case=case.name, target=target, seed=2171, family=family,
                pool=pool, budget=cap, policies=policies, replay=replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=schedules.TARGETS, required=True)
    parser.add_argument("--program", action="append", choices=startup.PROGRAMS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("INTENT_AUTOTUNE") == "0":
        parser.error("ranking needs normal autotuning")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in args.program or startup.PROGRAMS:
        # A previous policy's winning schedule must never replace the trial.
        with tempfile.TemporaryDirectory(prefix="intent-ranking-") as cache:
            previous = os.environ.get("INTENT_CACHE_DIR")
            os.environ["INTENT_CACHE_DIR"] = cache
            try:
                data = study(args.target, name)
            finally:
                if previous is None:
                    os.environ.pop("INTENT_CACHE_DIR", None)
                else:
                    os.environ["INTENT_CACHE_DIR"] = previous
        path = args.output / (name + ".json")
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        report = summarize(data)
        print(args.target, name, report["pairs"], report["uniform_over_guided"], flush=True)


if __name__ == "__main__":
    main()

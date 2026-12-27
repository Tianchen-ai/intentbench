"""Rebuild GPU success and performance statistics for the final submissions.

Only the standard library is required. Input times are in milliseconds. One
direct Triton observation and two lowerings of one IntentDSL submission are
required for every model/task pair, including failures and exclusions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ("direct", "intent_triton", "intent_cutile")
MODELS = ("gpt-5.6-luna", "glm-5.3-flash")
LANGUAGES = ("triton", "intentdsl")


def read_table(path, keys):
    result = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            if key in result:
                raise ValueError(f"duplicate row in {path.name}: {key}")
            result[key] = row
    return result


def write_table(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def aggregate_samples(series):
    """Paired A-B-B-A. A is the candidate and B is the task reference."""
    if len(series) != 4:
        raise ValueError("expected four series")
    for samples in series:
        if not 7 <= len(samples) <= 200 or not all(math.isfinite(x) and x > 0 for x in samples):
            raise ValueError("invalid event samples")
    a, b, c, d = map(median, series)
    candidate_ms, reference_ms = median((a, d)), median((b, c))
    return candidate_ms, reference_ms, reference_ms / candidate_ms


def verify_times(root, runs):
    measured = set()
    with gzip.open(root / "events.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = row["model"], row["task"], row["arm"]
            if key in measured or key not in runs or runs[key]["outcome"] != "accepted":
                raise ValueError(f"unexpected timing for {key}")
            measured.add(key)
            values = aggregate_samples(row["abba_ms"])
            for k, v in zip(("candidate_ms", "reference_ms", "speedup"), values):
                if not math.isclose(float(runs[key][k]), v, rel_tol=1e-6):
                    raise ValueError(f"event samples disagree with {key} {k}")
    if measured != {key for key, row in runs.items() if row["outcome"] == "accepted"}:
        raise ValueError("an accepted run lacks its samples")


def gmean(values):
    values = list(values)
    return geometric_mean(values) if values else None


def percentile(values, p):
    """Quantile with linear interpolation between consecutive order statistics."""
    data = sorted(values)
    if not data:
        return None
    i = (len(data) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return data[lo] + (data[hi] - data[lo]) * (i - lo)


def summarize(tasks, submissions, runs, models=MODELS):
    tasks = list(tasks)
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("need distinct task identifiers")
    if set(submissions) != {(m, t, lang) for m in models for t in tasks for lang in LANGUAGES}:
        raise ValueError("incomplete or unexpected writing sessions")
    if set(runs) != {(m, t, a) for m in models for t in tasks for a in ARMS}:
        raise ValueError("incomplete or unexpected target observations")
    for (m, t, arm), r in runs.items():
        sub = submissions[m, t, "triton" if arm == "direct" else "intentdsl"]
        checks = [r[k] == "1" for k in ("compiled", "executed", "numerical", "signature")]
        if checks[1] and not checks[0] or checks[2] and not checks[1]:
            raise ValueError(f"inconsistent stages for {m} {t} {arm}")
        if r["outcome"] == "accepted":
            if sub["status"] != "submitted" or not all(checks) or t == "sum_std":
                raise ValueError(f"accepted without all checks: {m} {t} {arm}")
            if not math.isclose(float(r["reference_ms"]) / float(r["candidate_ms"]),
                                float(r["speedup"]), rel_tol=1e-6):
                raise ValueError(f"invalid ratio for {m} {t} {arm}")
        elif any(r[k] for k in ("candidate_ms", "reference_ms", "speedup")):
            raise ValueError(f"timed a rejected output: {m} {t} {arm}")
    summary, paired_rows, counts, categories = {}, [], [], []
    for model in models:
        def eligible(t, a):
            return runs[model, t, a]["outcome"] == "accepted"

        def both(t):
            return all(eligible(t, a) for a in ARMS[1:])

        direct = {t for t in tasks if eligible(t, ARMS[0])}
        intent = {t for t in tasks if both(t)}
        intersection = direct & intent
        excluded = {t for t in tasks if any(runs[model, t, a]["pairing_note"] for a in ARMS)}
        paired = [t for t in tasks if t in intersection and t not in excluded]
        for t in paired:
            r = {a: runs[model, t, a] for a in ARMS}
            paired_rows.append(dict(
                model=model, task=t, **{a: float(r[a]["speedup"]) for a in ARMS},
                **{a + "_over_direct": float(r["direct"]["candidate_ms"]) /
                   float(r[a]["candidate_ms"]) for a in ARMS[1:]}))
        stats = dict(tasks=len(tasks), direct=len(direct), dual_intent=len(intent),
                     gain_percentage_points=100 * (len(intent) - len(direct)) / len(tasks),
                     both=len(intersection), intent_only=len(intent - direct),
                     direct_only=len(direct - intent), neither=len(set(tasks) - direct - intent),
                     paired=len(paired), excluded_pairs=sorted(intersection & excluded),
                     excluded_performance=sorted((direct | intent) & excluded))
        stats["performance"] = {}
        for a in ARMS:
            rs = [runs[model, t, a] for t in tasks]
            failures = Counter(r["outcome"] for r in rs if r["outcome"] != "accepted")
            for failure, count in sorted(failures.items()):
                categories.append(dict(model=model, arm=a, outcome=failure, tasks=count))
            counts.append(dict(
                model=model, arm=a, total=len(rs),
                **{field: sum(r[field] == "1" for r in rs)
                   for field in ("compiled", "executed", "numerical", "signature")},
                accepted=sum(r["outcome"] == "accepted" for r in rs)))
            speed = [float(runs[model, t, a]["speedup"]) for t in paired]
            scope = direct if a == "direct" else intent
            comparable = sorted(scope - excluded)
            stats["performance"][a] = dict(
                paired_count=len(speed), faster_than_reference=sum(x > 1 for x in speed),
                paired_gmean=gmean(speed), p10=percentile(speed, .1),
                median=percentile(speed, .5), p90=percentile(speed, .9),
                paired_over_direct=gmean(float(runs[model, t, "direct"]["candidate_ms"]) /
                                         float(runs[model, t, a]["candidate_ms"]) for t in paired),
                all_accepted_count=len(scope),
                comparable_accepted_count=len(comparable),
                comparable_accepted_gmean=gmean(float(runs[model, t, a]["speedup"]) for t in comparable))
        stats["writing"] = {}
        for language in LANGUAGES:
            ss = [submissions[model, t, language] for t in tasks]
            seconds = [float(row["elapsed_s"]) for row in ss]
            stats["writing"][language] = dict(
                submitted=sum(row["status"] == "submitted" for row in ss),
                median_session_s=median(seconds), p90_session_s=percentile(seconds, .9),
                total_session_s=sum(seconds),
                median_lookup_requests=median(int(row["lookup_requests"]) for row in ss),
                requested_more_than_three=sum(int(row["lookup_requests"]) > 3 for row in ss),
                feedback_rounds=sum(int(row["feedback_rounds"]) for row in ss))
        summary[model] = stats
    return summary, paired_rows, counts, categories


def results_text(summary, stages):
    """Render the primary comparisons from the same data as the CSV tables."""
    names = {
        "direct": "Direct Triton",
        "intent_triton": "IntentDSL to Triton",
        "intent_cutile": "IntentDSL to cuTile",
    }

    def ratio(value):
        return "n/a" if value is None else f"{value:.3f}×"

    lines = [
        "# GPU authoring results",
        "",
        "## Task coverage",
        "",
        "Each task contributes once per language. IntentDSL requires both GPU targets "
        "to accept the same submission. Gains are differences in percentage points.",
        "",
        "| Model | Tasks | Direct Triton | IntentDSL | Gain | Both | Direct only | IntentDSL only | Neither |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, d in summary.items():
        lines.append(f"| {model} | {d['tasks']} | {d['direct']} | {d['dual_intent']} "
                     f"| {d['gain_percentage_points']:+.1f} | {d['both']} | {d['direct_only']} "
                     f"| {d['intent_only']} | {d['neither']} |")
    lines.extend([
        "", "## Compilation and correctness", "",
        "Counts refer to complete calls. Acceptance also requires a valid wrapper and the prescribed effects.",
        "",
        "| Model | Path | Compiled | Executed | Numerical pass | Accepted |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for row in stages:
        lines.append(f"| {row['model']} | {names[row['arm']]} | {row['compiled']} | "
                     f"{row['executed']} | {row['numerical']} | {row['accepted']} |")
    lines.extend([
        "", "## Paired performance", "",
        "Each model uses its own [matched tasks](paired.csv). Values are geometric means "
        "of per-task speedups. A value above 1 indicates a lower latency than the comparator.",
        "",
        "| Model | Path | Matched tasks | Faster than reference | vs. task reference | vs. direct Triton |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for model, d in summary.items():
        for a, stats in d["performance"].items():
            base = "—" if a == "direct" else ratio(stats["paired_over_direct"])
            lines.append(f"| {model} | {names[a]} | {d['paired']} | {stats['faster_than_reference']} "
                         f"| {ratio(stats['paired_gmean'])} | {base} |")
    for model, d in summary.items():
        if d["excluded_performance"]:
            labels = ", ".join(f"`{task}`" for task in d["excluded_performance"])
            lines.extend(["", f"Coverage-only tasks for {model} include {labels}. "
                          "See the pairing note in [observations](../observations.csv)."])
    lines.extend([
        "", "## Performance across each language's accepted tasks", "",
        "These geometric means include tasks solved by only one language. The task sets differ. "
        "Use the matched results above to compare languages.",
        "",
        "| Model | Path | Accepted tasks | Comparable tasks | vs. task reference |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for model, d in summary.items():
        for a, stats in d["performance"].items():
            lines.append(f"| {model} | {names[a]} | {stats['all_accepted_count']} "
                         f"| {stats['comparable_accepted_count']} "
                         f"| {ratio(stats['comparable_accepted_gmean'])} |")
    lines.extend([
        "", "## Writing and debugging effort", "",
        "The writing session ends with the submission or timeout. Feedback counts cover "
        "external compile or execution rounds available to the model in those sessions.",
        "",
        "| Model | Language | Submitted | Median time (s) | 90th percentile (s) | Median manual requests | Feedback rounds |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for model, d in summary.items():
        for lang, w in d["writing"].items():
            title = "Triton" if lang == "triton" else "IntentDSL"
            lines.append(f"| {model} | {title} | {w['submitted']} | {w['median_session_s']:.2f} | "
                         f"{w['p90_session_s']:.2f} | {w['median_lookup_requests']:g} | "
                         f"{w['feedback_rounds']} |")
    lines.extend(["", "See the [evaluation method](../README.md), [failure categories](failures.csv) "
                  "and [per-task observations](../observations.csv) for details.", ""])
    return "\n".join(lines)


def rebuild(root, out):
    tasks = json.loads((root / "materials/order.json").read_text(encoding="utf-8"))
    if len(tasks) != 100:
        raise ValueError("expected the complete suite of 100 tasks")
    submissions = read_table(root / "submissions.csv", ("model", "task", "language"))
    runs = read_table(root / "observations.csv", ("model", "task", "arm"))
    summary, pairs, stages, categories = summarize(tasks, submissions, runs)
    verify_times(root, runs)
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "stages.csv", stages)
    write_table(out / "paired.csv", pairs)
    write_table(out / "failures.csv", categories)
    (out / "results.md").write_text(results_text(summary, stages), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = rebuild(args.directory, args.out or args.directory / "tables")
    for name, d in results.items():
        print(name, d["dual_intent"], "dual-target,", d["direct"], "direct,", d["paired"], "paired")

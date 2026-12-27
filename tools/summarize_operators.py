"""Summarize operator suite measurements using the Python standard library."""
import argparse
import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean


def summarize(path):
    groups, cases = defaultdict(list), {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["workload"], row["target"])
            tiers = cases.setdefault(key, set())
            tier = row["tier"]
            if tier in tiers:
                raise ValueError(f"Repeated input for {key} at {tier}")
            tiers.add(tier)
            values = (row["reference_ms"], row["candidate_ms"], row["speedup"])
            if tier == "tail":
                if row["state"] != "verified" or any(values):
                    raise ValueError(f"Expected a correctness-only input for {key}")
                continue
            ref, measured, ratio = map(float, values)
            if (row["state"] != "same_run" or not all(isfinite(v) and v > 0 for v in (ref, measured, ratio))
                    or not isclose(ref / measured, ratio, rel_tol=1e-8)):
                raise ValueError(f"Inconsistent timing for {key} at {tier}")
            groups[row["family"]].append(ratio)
    for key, tiers in cases.items():
        if tiers != {"small", "medium", "large", "tail"}:
            raise ValueError(f"Incomplete size set for {key}")
    print(f"{'Family':26} {'Pairs':>5} {'At parity or faster':>21} {'Minimum':>10} {'GM':>9}")
    for name, values in groups.items():
        wins = sum(v >= 1 for v in values)
        print(f"{name:26} {len(values):5} {wins:21} {min(values):10.3f} {geometric_mean(values):9.3f}")
    print(f"{sum(map(len, groups.values()))} pairs and {len(cases)} tail checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "results/operators/suite.csv")
    summarize(parser.parse_args().file)

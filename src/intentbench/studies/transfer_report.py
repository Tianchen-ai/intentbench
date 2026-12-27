"""Recompute projection comparisons from the saved paired rounds."""
import argparse
import csv
import json
import math
from pathlib import Path

from .transfer import CONTROL_ONLY, DEVICE, SIZES, TIERS, summarize


def comparisons(paths):
    seen = set()
    for path in paths:
        path = Path(path)
        env = json.loads((path / "environment.json").read_text())
        target = env["target"]
        if target not in DEVICE:
            raise ValueError(f"unknown target {target}")
        for name in SIZES:
            for tier in TIERS:
                source = path / f"{name}-{tier}.json"
                if not source.exists():
                    continue
                record = json.loads(source.read_text())
                key = (target, name, tier)
                if key in seen:
                    raise ValueError(f"duplicate run {key}")
                seen.add(key)
                if (record["target"], record["program"], record["tier"]) != key:
                    raise ValueError(f"wrong program or input in {source}")
                if "error" in record:
                    raise ValueError(f"unsuccessful execution at {key}: {record['error']}")
                errors = record["generated_errors"]
                if not errors or not all(math.isfinite(v) and v >= 0 for v in errors):
                    raise ValueError(f"missing numerical observation at {key}")
                base = dict(target=target, program=name, tier=tier,
                            inputs=" ".join("x".join(map(str, s)) for s in record["shapes"]),
                            dtype=record["dtype"], seed=record["seed"],
                            max_abs_error=max(errors), policy=record["policy"])
                for field, reference in (("comparison", "torch"), ("reuse", "full_grid")):
                    if field not in record:
                        continue
                    if field == "comparison":
                        if (target == "rvv" or name in CONTROL_ONLY or
                                record["reference"] != reference or not record["reference_errors"]):
                            raise ValueError(f"missing matched reference at {key}")
                    else:
                        full = record["full_grid"]
                        if (name != "gram_residual" or not full["errors"] or
                                full.get("panel") != record.get("panel") or
                                full.get("producer_launch") != record.get("producer_launch") or
                                not 0 < record["products"] < full["products"]):
                            raise ValueError(f"unmatched schedule at {key}")
                    result = dict(base, reference=reference, **summarize(record, field))
                    if field == "reuse":
                        result.update(products=record["products"], full_products=full["products"],
                                      panel="x".join(map(str, record.get("panel", ()))))
                    yield result
                if not record.get("comparison") and not record.get("reuse"):
                    yield dict(base, reference="", state="checked")


def write_csv(paths, output):
    rows = list(comparisons(paths))
    if not rows:
        raise ValueError("no transfer observations")
    with Path(output).open("x", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = write_csv(args.runs, args.output)
    for row in rows:
        print(row["target"], row["program"], row["tier"], row["reference"],
              row.get("reference_over_generated", row["state"]))


if __name__ == "__main__":
    main()

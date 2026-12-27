"""Reconstruct paper populations from their original rows, preserving units and exclusions."""

from collections import defaultdict
import csv
from dataclasses import dataclass, asdict
from functools import cache
import json
from pathlib import Path
from statistics import geometric_mean, median


TABLES = {
    "gpu": "data/gpu/results.csv",
    "cpu": "data/cpu/results.csv",
    "riscv": "data/cpu/riscv.csv",
    "mlu": "data/mlu/results.csv",
    "passes": "data/passes/results.csv",
    "table5": "checks/table5.csv",
}


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class Record:
    source: str
    record: int
    device: str
    corpus: str
    kernel: str
    case: str
    target: str
    reference: str
    scope: str
    author: str
    adapter: str

    @property
    def key(self):
        return f"{self.source}/{self.record}/{self.target}"

    @property
    def task(self):
        return self.corpus, self.kernel, self.case

    @property
    def group(self):
        if self.source == "gpu":
            return self.device, self.corpus, self.target
        if self.source == "passes":
            return self.device, self.kernel, self.target
        return self.device, self.reference, self.target


@cache
def catalog():
    records = tuple(Record(**dict(row, record=int(row["record"])))
                    for row in rows(Path(__file__).with_name("catalog.csv")))
    if len(records) != len({r.key for r in records}):
        raise ValueError("two study records refer to the same original cell")
    return records


def complete_gpu(records):
    axes = defaultdict(set)
    for record in records:
        if record.source == "gpu":
            axes[record.task].add((record.device, record.target))
    grid = {(d, t) for d in ("H100", "RTX 5090D") for t in ("triton", "cutile")}
    return {task for task, present in axes.items() if present == grid}


def originals(root):
    """Yield records with reference / candidate ratios and unmodified source fields."""
    root = Path(root)
    tables = {key: rows(root / name) for key, name in TABLES.items()}
    for record in catalog():
        row = tables[record.source][record.record - 1]
        if record.source == "table5":
            if (row["case_id"], row["device"]) != (record.corpus, record.device):
                raise ValueError(f"unexpected Table 5 coordinate for {record.key}")
            speedup = float(row[record.target])
        elif record.source == "passes":
            if (row["experiment"], row["device"], row["case"], row["stage"].split("-")[-1],
                {"weft": "rvv"}.get(row["target"], row["target"])) != (
                    record.kernel, record.device, record.case, record.corpus, record.target):
                raise ValueError(f"unexpected mechanism coordinate for {record.key}")
            speedup = float(row["speedup"]) if record.corpus == "on" else None
        else:
            if (row["kernel"], row["case"]) != (record.kernel, record.case):
                raise ValueError(f"unexpected workload for {record.key}")
            if record.source == "gpu" and (row["device"], row["corpus"].lower(), row["target"].lower()) != (
                    record.device, record.corpus, record.target):
                raise ValueError(f"unexpected GPU coordinate for {record.key}")
            if record.source == "cpu" and (row["device"], row["baseline"]) != (record.device, record.reference):
                raise ValueError(f"unexpected CPU coordinate for {record.key}")
            if record.source == "mlu":
                speedup = (float(row["source_p50_ms"]) / float(row["generated_p50_ms"])
                           if row["source_p50_ms"] else None)
            else:
                speedup = float(row["speedup"])
        yield record, speedup, row


def agents(root):
    index = Path(root) / "data/agent"
    programs = rows(index / "performance_index.csv")
    result = {}
    for name, table, unit in (("Luna", "results.csv", "us"), ("GLM", "h100-glm.csv", "ms")):
        tasks = rows(index / table)
        if len({r["task"] for r in tasks}) != len(tasks):
            raise ValueError(f"duplicate task in {table}")
        matched = []
        for row in tasks:
            if name == "Luna":
                keep = (row["eligible_gpu"].lower() == "true" and "identity shortcut" not in row["note"]
                        and row["intent_triton_status"] == row["intent_cutile_status"] == "pass")
                suffix = ""
            else:
                keep = (row["intent_triton_performance_status"] == row["intent_cutile_performance_status"] == "pass"
                        and "excluded from matched" not in row["performance_note"].lower())
                suffix = "_performance"
            if keep and row["agent_triton_status"] == "pass":
                latency = {backend: float(row["intent_" + backend + suffix + "_" + unit])
                           for backend in ("triton", "cutile")}
                matched.append(dict(task=row["task"], reference=float(row["reference_" + unit]),
                                    agent=float(row["agent_triton_" + unit]), **latency))
        result[name] = dict(tasks=len(tasks), pairs=len(matched), unit=unit, matched=matched,
                            programs=sum(p["model"] == name and p["target_use"] == "hardware"
                                         for p in programs))
    return result


def summarize(root):
    records = list(originals(root))
    main = complete_gpu(catalog())
    groups = defaultdict(list)
    for record, speedup, row in records:
        if record.source == "gpu" and record.task in main:
            groups[record.group].append(speedup)
    gpu = [{"device": d, "corpus": c, "target": t, "count": len(vals),
            "geomean": geometric_mean(vals), "median": median(vals),
            "at_least_95_percent": sum(v >= .95 for v in vals)}
           for (d, c, t), vals in sorted(groups.items())]
    return dict(
        gpu=gpu, gpu_complete=sum(g["count"] for g in gpu),
        gpu_supplementary=sum(r.source == "gpu" and r.task not in main for r, _, _ in records),
        agents=agents(root), flashinfer_attempts=len(rows(Path(root) / "data/flashinfer/results.csv")),
        records=[dict(**asdict(r), key=r.key, source_path=TABLES[r.source],
                      historical_speedup=speedup, fields=row) for r, speedup, row in records],
    )


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = summarize(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "original.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key, values in (("gpu", report["gpu"]), ("catalog", report["records"])):
        with (args.output / (key + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, [k for k in values[0] if k != "fields"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(values)
    print(f"GPU comparisons {report['gpu_complete']} complete, {report['gpu_supplementary']} partial")
    print(f"At least 95% of reference performance {sum(g['at_least_95_percent'] for g in report['gpu'])}")
    for model, data in report["agents"].items():
        print(f"{model} {data['pairs']} matched performance pairs, {data['tasks']} tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

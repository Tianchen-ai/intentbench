"""Extract the submitted study tables needed by offline artifact reconstruction."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from intentbench.studies import accounting, archive


FILES = {**archive.TABLES, "attempts": "data/flashinfer/results.csv"}
FIELDS = {
    "gpu": "device corpus target kernel case generated_ms reference_ms speedup normalized_latency status",
    "cpu": "device kernel case baseline generated_ms reference_ms speedup status",
    "riscv": "output_language device kernel case baseline generated_ms reference_ms speedup status",
    "mlu": "kernel case generated_p50_ms source_p50_ms ratio status",
    "passes": "experiment stage device target case latency_ms speedup status",
    "table5": "device case_id label triton cutile",
    "attempts": ("device case_id corpus kernel case flashinfer_backend flashinfer_ms "
                 "historical_intent_triton_ms historical_intent_cutile_ms "
                 "historical_reference_triton_ms historical_reference_cutile_ms "
                 "historical_intent_triton_over_flashinfer historical_intent_cutile_over_flashinfer "
                 "status timing shared_gpu"),
}


def project(source, destination):
    """Keep source order, units and original decimal strings, including failed attempts."""
    expected = {name: max(r.record for r in archive.catalog() if r.source == name)
                for name in archive.TABLES}
    for name, path in FILES.items():
        fields = FIELDS[name].split()
        entries = archive.rows(source / path)
        if name == "attempts":
            if Counter(row["status"] for row in entries) != {"pass": 21, "error": 3}:
                raise ValueError("incomplete submission attempt population")
        elif len(entries) != expected[name]:
            raise ValueError(f"unexpected row count in {path}")
        target = destination / path
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("x", encoding="utf-8", newline="") as stream:
            out = csv.DictWriter(stream, fields, lineterminator="\n")
            out.writeheader()
            for row in entries:
                if any(row.get(k) is None for k in fields):
                    raise ValueError(f"missing submission field in {path}")
                out.writerow({key: row[key] for key in fields})


def prepare(source, output):
    if output.exists():
        raise FileExistsError(output)
    original = list(accounting._submission_rows(source))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        tables = Path(temp) / "tables"
        project(source, tables)
        if list(accounting._submission_rows(tables)) != original:
            raise ValueError("submission observations changed during export")
        tables.rename(output)
    return len(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    count = prepare(args.source, args.output)
    print(f"Exported {count} historical positions to {args.output}")

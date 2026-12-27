"""Cold, cached and independently replayed costs for the five schedule studies.

Invoke as python -m intentbench.studies.startup. The same schedule workload
supplies all tensors and its FP64 reference. Each cold worker has private
compiler caches. Imports, input generation and oracle work precede the clock.
"""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

from ..harness.numerics import evaluate_outputs
from ..harness.timing import has_contention, interleave_calls, tuning_window
from ..implementations.program import bind_definition, extract_intent_permissions
from ..intent_examples import load_intent_examples
from ..model import Environment, Measurement
from ..workloads import schedules, streaming
from ..workloads._domain_common import transfer_tensors


PROGRAMS = {
    "softmax": "medium", "gemm_nt": "large", "online_attention": "medium",
    "grouped_attention": "medium", "row_entropy": "large",
}
POLICIES = {"model": False, "default": None, "expanded": {"budget": 8}}
EXTRA = "attention_statistics"


def amortize(extra_ms, original_ms, optimized_ms):
    if not original_ms > optimized_ms:
        return None
    return max(0, math.ceil(extra_ms / (original_ms - optimized_ms)))


def _identity(row):
    """Launch provenance can differ even when the physical decisions agree."""
    ident = row["selection"]["runtime_identity"]
    if not ident.get("structures") or ident.get("row_id") is None:
        raise ValueError("payback requires the complete execution choice")
    return {k: v for k, v in ident.items() if k != "row_selection"}


def _replay(row):
    rounds = row["rounds"]
    values = {r["round"]: r["median_ms"] for r in rounds}
    if (not rounds or len(values) != len(rounds) or
            any(not math.isfinite(x) or x <= 0 for x in values.values())):
        raise ValueError("expected one positive timing per replay round")
    return values


def payback(original, alternative):
    """Estimate additional calls after first use from matched cold starts.

    One repetition is one independent choice of the two schedules. Treat
    interleaved rounds as repeat measures of that choice. A tiny difference
    between two executions of the same launch cannot amortize a search.
    """
    pairs = []
    for a, b in zip(original, alternative, strict=True):
        if a["repeat"] != b["repeat"]:
            raise ValueError("unmatched cold repetitions")
        same = _identity(a) == _identity(b)
        x, y = _replay(a), _replay(b)
        if x.keys() != y.keys():
            raise ValueError("unmatched replay rounds")
        floors = [r["timing"].get("timer_floor_us") for r in (a, b)]
        if any(v is None or not math.isfinite(v) or v < 0 for v in floors):
            raise ValueError("a timer resolution is required for payback")
        saving = 0. if same else median(x[i] - y[i] for i in x)
        extra = b["first_ms"] - a["first_ms"]
        if not math.isfinite(extra):
            raise ValueError("nonfinite first-use difference")
        pairs.append(dict(repeat=a["repeat"], same_config=same,
                          extra_ms=extra, saving_ms=saving, rounds=len(x),
                          resolution_ms=max(floors) / 1000))
    if not pairs:
        raise ValueError("missing cold repetitions")
    same = sum(p["same_config"] for p in pairs)
    saved = [p["saving_ms"] for p in pairs]
    extra = [p["extra_ms"] for p in pairs]
    calls = None

    def resolved(p):
        s, floor = abs(p["saving_ms"]), p["resolution_ms"]
        return s > floor and not math.isclose(s, floor, rel_tol=1e-9)

    if same == len(pairs):
        status = "same_config"
    elif len(pairs) < 3 or min(p["rounds"] for p in pairs) < 3:
        status = "insufficient_repeats"
    elif all(resolved(p) and p["saving_ms"] > 0 for p in pairs):
        status = "measurable"
        calls = amortize(median(extra), median(saved), 0.)
    elif all(resolved(p) and p["saving_ms"] < 0 for p in pairs):
        status = "slower"
    elif not any(map(resolved, pairs)):
        status = "within_noise"
    else:
        status = "inconsistent"
    return dict(status=status, calls=calls, same_config_repeats=same,
                extra_ms=median(extra), saving_ms=median(saved), repetitions=pairs)


def inputs(target, name):
    device = {"mojo": "cpu", "bangc": "mlu"}.get(target, "cuda:0")
    if device == "mlu":
        import torch_mlu  # noqa: F401
    if name == EXTRA:
        task = streaming.build(name)
        case = next(c for c in task.cases if c.name == "2x8x2048x2048x128")
    else:
        task = schedules.build(name)
        case = task.cases[schedules.TIERS.index(PROGRAMS[name])]
    data = task.inputs(case, 2171)
    reference = task.oracle(case, data)
    args = data if device == "cpu" else transfer_tensors(data, device)
    if name == EXTRA:
        # Use the same author definition and validity convention as the
        # matched, finite-input single-pass comparison.
        reference = reference, task.fp64_oracle(case, data)
        args = (*args, True)
    return task, case, args, reference, device


def synchronize(device):
    if device != "cpu":
        import torch
        getattr(torch, device.partition(":")[0]).synchronize()


def check(value, task, reference, permissions=None):
    if isinstance(value, (tuple, list)):
        actual = tuple(t.detach().cpu().numpy() if hasattr(t, "detach") else t for t in value)
        ordinary, gold = reference
        for x, y in zip(actual, ordinary, strict=True):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError("incompatible result ABI")
        verdict = evaluate_outputs(actual, ordinary, gold, permissions=permissions)
        if not verdict.passed:
            raise ValueError(verdict.summary)
        return float(max(np.max(np.abs(x - y)) for x, y in zip(actual, gold, strict=True)))
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if value.shape != reference.shape or value.dtype != reference.dtype:
        raise ValueError("incompatible result ABI")
    tol = task.tolerance
    np.testing.assert_allclose(value, reference, atol=tol.atol, rtol=tol.rtol, equal_nan=False)
    return float(np.max(np.abs(value.astype(np.float64) - reference)))


def worker(target, name, mode):
    import intentdsl as I

    task, case, args, reference, device = inputs(target, name)
    author = getattr(load_intent_examples(), name)
    synchronize(device)
    metadata = {}
    start = perf_counter()
    kernel = I.jit(author, backend=target, tuning=POLICIES[mode])
    created = perf_counter()
    call = kernel.prepare(*args)
    prepared = perf_counter()
    call.compile()
    built = perf_counter()
    # Acquire a reservation after compilation. Both the observed wall time
    # and time spent inside the reservation are useful for a shared machine.
    with tuning_window(device, metadata):
        acquired = perf_counter()
        if hasattr(call, "tune"):
            call.tune()
        selected = perf_counter()
        call.execute()
        out = call.result()
        synchronize(device)
        returned = perf_counter()
        def saved(t):
            return t.copy() if device == "cpu" else t.clone()
        initial = tuple(saved(t) for t in out) if isinstance(out, (tuple, list)) else saved(out)
        synchronize(device)
        reusable = perf_counter()
        call.execute()
        synchronize(device)
        repeated = perf_counter()
    permissions = extract_intent_permissions(kernel, call, args, target) if name == EXTRA else None
    error = max(check(x, task, reference, permissions) for x in (initial, call.result()))
    report = call.tuning_report()
    if target == "cutile":
        from ..harness.devices.cubin import collect_images
        collect_images(call, report)
    model = getattr(call, "model_receipt", call.receipt)
    identity = report["runtime_identity"]
    family = report.get("schedule", {}).get("family") or model["decisions"][0]["family"]
    pair = dict(structure=identity["structures"][family], row_id=identity["row_id"])
    choices = next((g["ranked"] for g in model.get("alternatives", []) if g["family"] == family), ())
    entries = report.get("schedule", {}).get("entries")
    if entries is None:
        entries = [dict(samples_us=row["samples"]) for row in report.get("trials_us", [])]
    hit = report.get("schedule", {}).get("cached", False)
    return dict(program=name, case=case.name, target=target, policy=mode,
                seed=2171, by_members=name == EXTRA,
                wall_ms=1000*(returned-start), reservation_ms=1000*(acquired-built),
                first_ms=1000*((built-start)+(returned-acquired)),
                frontend_ms=1000*(created-start), prepare_ms=1000*(prepared-created),
                build_ms=1000*(built-prepared), search_ms=1000*(selected-acquired),
                publish_ms=1000*(returned-selected), prepared_reuse_ms=1000*(repeated-reusable),
                legal_structures=len(choices) or 1, attempted=1 if hit else len(entries) or 1,
                timed=0 if hit else sum(bool(r.get("samples_us")) for r in entries),
                mlir_compiles=kernel.mlir_compiles, cache_hits=kernel.disk_cache_hits,
                peak_error=error, pair=pair, family=family, selection=report, **metadata)


def replay(target, name, records):
    task, case, args, reference, device = inputs(target, name)
    calls = []
    for row in records:
        env = Environment(device=device, threads=int(os.environ.get("INTENT_CPU_THREADS", 1)),
                          options={"compiler": {"tuning": {"fixed": row["pair"]}}})
        # Use the same public adapter as the study, with an already transferred
        # argument tuple for every implementation.
        call = bind_definition(getattr(load_intent_examples(env), name), target, args, env, device,
                               author_program=name)
        call.compile()
        if call.reset:
            call.reset()
        call.launch()
        synchronize(device)
        check(call.result(), task, reference, call.permissions() if name == EXTRA else None)
        actual = call.tuning_report()["runtime_identity"]
        expected = row["selection"]["runtime_identity"]
        for field in ("structures", "row_id", "native"):
            if actual.get(field) != expected.get(field):
                raise ValueError(f"{name} {field} changed on independent replay")
        calls.append(call)
    setting = Measurement(paired_rounds=5, samples=15, warmup=5,
                          cache="flush" if device.startswith("cuda") else "warm")
    rounds = interleave_calls(calls, setting)
    for row, call, samples in zip(records, calls, rounds, strict=True):
        row["rounds"] = samples
        row["steady_ms"] = median(r["median_ms"] for r in samples)
        row["contended"] = has_contention(call.metadata)
        row["timing"] = {key: value for key, value in call.metadata.items()
                         if key in ("contention", "gpu_window", "timer_floor_us", "measurement_contract")}
    return records


def isolated(target, name, mode, cache):
    env = os.environ.copy()
    for key in ("INTENT_CACHE_DIR", "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "CUDA_TILE_CACHE_DIR",
                "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        env[key] = str(cache / key)
        Path(env[key]).mkdir(exist_ok=True)
    cmd = [sys.executable, "-B", "-m", "intentbench.studies.startup", "--target", target,
           "--program", name, "--worker", mode]
    output = subprocess.check_output(cmd, env=env, text=True)
    return json.loads(output.splitlines()[-1])


def run_case(target, name, output, repeats):
    rows = []
    for i in range(repeats):
        records = []
        modes = list(POLICIES)
        modes = modes[i % len(modes):] + modes[:i % len(modes)]
        for mode in modes:
            with tempfile.TemporaryDirectory(prefix="intent-first-") as cache:
                cold = isolated(target, name, mode, Path(cache))
                warm = isolated(target, name, mode, Path(cache))
            if (cold["pair"] != warm["pair"] or warm["mlir_compiles"] or warm["timed"] or
                    _identity(cold) != _identity(warm)):
                raise ValueError("cross-process cache did not replay the cold winner")
            cold.update(repeat=i, warm=warm)
            records.append(cold)
        rows.extend(replay(target, name, records))
        output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return summarize(target, name, rows, repeats)


def summarize(target, name, rows, repeats):
    if any(r["contended"] for r in rows):
        return {"status": "contention", "program": name}
    stats, runs = {}, {}
    if len(rows) != repeats * len(POLICIES) or repeats < 1:
        raise ValueError("each policy must be evaluated once per repetition")
    for mode in POLICIES:
        group = sorted((r for r in rows if r["policy"] == mode), key=lambda r: r["repeat"])
        runs[mode] = group
        if [r["repeat"] for r in group] != list(range(repeats)):
            raise ValueError("each policy must be evaluated once per repetition")
        stats[mode] = {k: median(r[k] for r in group) for k in
                       ("first_ms", "wall_ms", "frontend_ms", "prepare_ms", "build_ms",
                        "search_ms", "publish_ms", "prepared_reuse_ms", "steady_ms",
                        "legal_structures", "attempted", "timed", "mlir_compiles")}
        stats[mode]["cached_first_ms"] = median(r["warm"]["first_ms"] for r in group)
    costs = {a + "_to_" + b: payback(runs[a], runs[b]) for a, b in (
        ("model", "default"), ("model", "expanded"), ("default", "expanded"))}
    for mode in ("default", "expanded"):
        stats[mode]["payback_calls"] = costs["model_to_" + mode]["calls"]
    default, expanded = stats["default"], stats["expanded"]
    gap = default["steady_ms"] / expanded["steady_ms"]
    return dict(program=name, target=target, case=rows[0]["case"], repeats=repeats, policies=stats,
                relative_latency=gap, within_five_percent=gap <= 1.05,
                payback=costs, expansion_payback_calls=costs["default_to_expanded"]["calls"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=schedules.TARGETS, required=True)
    parser.add_argument("--program", choices=(*PROGRAMS, EXTRA), action="append")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=POLICIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.target, args.program[0], args.worker), allow_nan=False))
        return
    if not args.output or args.repeats < 1:
        parser.error("specify a fresh output directory and positive repeat count")
    if os.environ.get("INTENT_AUTOTUNE") == "0" or os.environ.get("INTENT_ALWAYS_COMPILE") == "1":
        parser.error("this comparison requires ordinary timing and cache reuse")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for name in args.program or PROGRAMS:
        result = run_case(args.target, name, args.output / (name + ".json"), args.repeats)
        summary.append(result)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(name, result.get("relative_latency", result.get("status")), flush=True)


if __name__ == "__main__":
    main()

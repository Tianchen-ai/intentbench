"""Paired CUDA graph measurements for repeated and rotating inputs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics

import numpy as np

from ..harness import device_window
from ..model import Environment
from ..workloads.streaming import build

TRANSFER_CASES = ("384x6143", "384x8192", "384x8195", "96x24577", "64x32771")


def paired_ratio(reference, candidate, seed=2903):
    """Resample rounds, keeping all methods and within-round observations together."""
    if len(reference) != len(candidate) or not candidate:
        raise ValueError("every method must have one measurement per round")
    logs = np.log(np.asarray(reference) / np.asarray(candidate))
    if not np.isfinite(logs).all():
        raise ValueError("all timings must be finite and positive")
    rng = np.random.default_rng(seed)
    draws = rng.choice(logs, (10000, len(logs)))
    lo, hi = np.exp(np.percentile(draws.mean(axis=1), [2.5, 97.5]))
    return {"speedup": float(np.exp(logs.mean())), "lo95": float(lo), "hi95": float(hi)}


def schedule(methods, rounds):
    for i in range(rounds):
        k = (i // 2) % len(methods)
        order = methods[k:] + methods[:k]
        modes = ["rotate", "reuse"] if i % 2 else ["reuse", "rotate"]
        for mode in modes:
            for method in order:
                yield i, mode, method


def _trial(torch, graph, options):
    for _ in range(options.warmup):
        graph.replay()
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(options.samples + 1)]
    marks[0].record()
    for mark in marks[1:]:
        graph.replay()
        mark.record()
    marks[-1].synchronize()
    return [a.elapsed_time(b) * 1000.0 / options.calls for a, b in zip(marks, marks[1:])]


def _capture(torch, implementation, case, values, expected, env, stack, options):
    # Inputs are already on this GPU. No copies or initialization belong to the graph.
    calls = []
    for x in values:
        call = implementation.prepare(case, (x,), env)
        if call.close:
            stack.callback(call.close)
        if call.compile:
            call.compile()
        if call.reset:
            call.reset()
        call.launch()
        calls.append(call)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for call in calls:
            call.launch()
    graph.replay()
    outputs = [call.result() for call in calls]
    if len({y.data_ptr() for y in outputs}) != options.calls:
        raise RuntimeError("graph outputs must be independently observable")
    actual = torch.stack(outputs).double()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    report = {"max_abs": float((actual - expected).abs().max().item()),
              "output_count": len(outputs)}
    if calls[0].provenance:
        report["provenance"] = calls[0].provenance()
    if calls[0].tuning_report:
        selections = [call.tuning_report() for call in calls]
        report["selection"] = selections[0]
        report["row_ids"] = [s.get("winner_row_id") for s in selections]
    return graph, calls, report


def measure(case, workload, env, options, generator):
    import torch

    m, n = case.parameters["rows"], case.parameters["columns"]
    props = torch.cuda.get_device_properties(env.device)
    l2 = int(getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0))
    total = options.calls * m * n * 4
    if not l2 or total <= 2 * l2:
        raise ValueError(f"rotating inputs must exceed two L2 capacities ({total} vs {2*l2})")
    inputs = [torch.randn((m, n), generator=generator, device=env.device,
                          dtype=torch.float32) for _ in range(options.calls)]
    if len({x.data_ptr() for x in inputs}) != options.calls:
        raise RuntimeError("expected distinct rotating allocations")
    expected = []
    for value in inputs:
        logp = value.double().log_softmax(dim=-1)
        expected.append(-(logp.exp() * logp).sum(dim=-1))
    truth = torch.stack(expected)
    methods = options.impl
    rows = {"case": case.name, "workload": workload.name, "seed": options.seed,
            "calls": options.calls, "warmup": options.warmup, "device": props.name,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "timing": "paired_cuda_graph_us_per_call", "l2_bytes": l2,
            "rotating_bytes": total, "reuse_bytes": m * n * 4,
            "methods": {}, "measurements": [], "comparisons": []}
    keep = {}
    with ExitStack() as stack:
        for method in methods:
            rows["methods"][method] = {}
            for mode in ("reuse", "rotate"):
                xs = inputs if mode == "rotate" else [inputs[0]] * options.calls
                oracle = truth if mode == "rotate" else truth[:1].expand_as(truth)
                graph, calls, report = _capture(torch, workload.implementations[method], case,
                                                xs, oracle, env, stack, options)
                keep[method, mode] = (graph, calls)
                rows["methods"][method][mode] = report
        with device_window(env.device):
            for i, mode, method in schedule(methods, options.rounds):
                values = _trial(torch, keep[method, mode][0], options)
                rows["measurements"].append({"round": i, "inputs": mode, "method": method,
                                             "median_us": statistics.median(values),
                                             "samples_us": values})
    for mode in ("reuse", "rotate"):
        medians = {method: [v["median_us"] for v in rows["measurements"]
                            if v["inputs"] == mode and v["method"] == method] for method in methods}
        for method in methods:
            rows["methods"][method][mode]["median_us"] = statistics.median(medians[method])
            for ref in methods:
                if method.startswith("intent:") and not ref.startswith("intent:"):
                    stats = paired_ratio(medians[ref], medians[method], options.seed)
                    rows["comparisons"].append({"inputs": mode, "method": method, "reference": ref, **stats})
    return rows


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(prog="intentbench experiment replay")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=TRANSFER_CASES)
    parser.add_argument("--impl", action="append")
    parser.add_argument("--seed", type=int, default=2903)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--compiler-options", type=json.loads, default={})
    args = parser.parse_args(argv)
    if min(args.rounds, args.calls, args.samples) < 1 or args.warmup < 0:
        parser.error("measurement counts must be positive")
    args.impl = args.impl or ["intent:triton", "intent:cutile", "inductor", "inductor:log_softmax"]
    if len(set(args.impl)) != len(args.impl):
        parser.error("duplicate implementation")
    env = Environment(device=args.device, options={"compiler": args.compiler_options})
    workload = build("row_entropy")
    for name in args.impl:
        if name not in workload.implementations:
            parser.error(f"unknown implementation {name!r}")
    cases = {c.name: c for c in workload.cases}
    args.output.mkdir(exist_ok=False, parents=True)
    with torch.cuda.device(args.device), torch.cuda.stream(torch.cuda.Stream(device=args.device)):
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
        for name in args.case or TRANSFER_CASES:
            row = measure(cases[name], workload, env, args, generator)
            row["compiler_options"] = args.compiler_options
            (args.output / f"{name}.json").write_text(json.dumps(row, allow_nan=False, indent=2) + "\n")
            print(name, json.dumps(row["comparisons"]), flush=True)
    return 0

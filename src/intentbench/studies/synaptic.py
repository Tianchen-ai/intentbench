"""Frozen compiler transfer of the delayed-reset operator in docs/synaptic-transfer.md."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
from statistics import median

import numpy as np

from ..harness.devices import attach_device_call
from ..harness.timing import (execute_timed_stages, has_contention, interleave_calls,
                              tuning_window, verify_rounds)
from ..model import Measurement, PreparedCall
from ..references.synaptic import buffers, variants
from ..workloads._domain_common import transfer_tensors
from .synaptic_inputs import SHAPES, TIMED, check_snntorch, inputs, oracle, validate


DEVICES = {"triton": "cuda:0", "cutile": "cuda:0", "bangc": "mlu", "mojo": "cpu"}
SUFFIX = {"triton": ".py", "cutile": ".py", "bangc": ".mlu", "mojo": ".mojo"}


def generate(target, values, path, stack):
    import intentdsl as I
    from ..fixtures.synaptic import synaptic

    device = DEVICES[target]
    kernel = I.jit(synaptic, backend=target, tuning={"budget": 6})
    out = buffers(values, device)
    bound = kernel.prepare(*values, outputs=out)
    bound.compile()
    call = PreparedCall(bound.execute, bound.result, device=device, replayable=True)
    with tuning_window(device, call.metadata):
        bound.tune()
    report = bound.tuning_report()
    schedule = report["schedule"]
    if schedule["budget"] != 6 or not 1 <= len(schedule["entries"]) <= 6:
        raise ValueError("expected a bounded search over whole launches")
    module = bound.artifact.data
    path.write_text(module["source"])
    call = attach_device_call(call, native_source=bound)
    if call.close:
        stack.callback(call.close)
    return call, dict(source=path.name, schedule=schedule,
                      identity=report["runtime_identity"], domain=module["domain"],
                      resources=report.get("native_resources"))


def checked(call, expected, details):
    with execute_timed_stages(call, Measurement(enabled=False)):
        outputs = tuple(x.detach().cpu().numpy() if hasattr(x, "detach") else x
                        for x in call.result())
        details["max_abs_error"] = validate(outputs, expected)
        return tuple(x.copy() for x in outputs)


def split_check(target, values, expected, path):
    x, s, u = values
    device = DEVICES[target]
    parts = []
    launches = []
    for i, step in enumerate(np.array_split(x, [x.shape[1] // 2], axis=1)):
        args = (np.ascontiguousarray(step), s, u)
        gold = oracle(args)
        tensors = args if device == "cpu" else transfer_tensors(args, device)
        with ExitStack() as stack:
            call, record = generate(target, tensors, path.with_name(f"{path.stem}-part{i}{path.suffix}"), stack)
            events, s, u = checked(call, gold, record)
            parts.append(events)
            launches.append(record)
    return dict(parts=launches, max_abs_error=validate((np.concatenate(parts, axis=1), s, u), expected))


def timing(calls, rounds):
    settings = (Measurement(method="cuda_graph", protocol="cuda_external", cache="flush",
                            paired_rounds=rounds, samples=50, warmup=25)
                if calls[0].device == "cuda:0" else
                Measurement(cache="warm", paired_rounds=rounds, samples=7, warmup_ms=25))
    observations = interleave_calls(calls, settings)
    return dict(settings=asdict(settings), rounds=observations,
                clean=not any(has_contention(c.metadata) for c in calls),
                contention=[c.metadata["contention"] for c in calls])


def latency(samples):
    return median(r["median_ms"] for r in samples)


def results(record):
    search, final = record["selection"], record["comparison"]
    if not search["clean"] or not final["clean"]:
        raise ValueError("invalid timing window")
    if len(record["references"]) != 6:
        raise ValueError("incomplete reference search")
    samples = 50 if DEVICES[record["target"]] == "cuda:0" else 7
    verify_rounds(search, 6, 3, samples)
    verify_rounds(final, 2, 6, samples)
    selected = min(range(6), key=lambda i: latency(search["rounds"][i]))
    if selected != record["winner"]:
        raise ValueError("reference winner disagrees with search")
    generated, control = final["rounds"]
    ratios = [r["median_ms"] / g["median_ms"] for g, r in zip(generated, control, strict=True)]
    return dict(generated_ms=latency(generated), control_ms=latency(control),
                reference_over_generated=median(ratios), ratios=ratios)


def run(target, case, root, measure=True, verify_module=False):
    values = inputs(case)
    expected = oracle(values)
    device = DEVICES[target]
    info = dict(target=target, case=case, shape=SHAPES[case], seed=6127 + values[0].shape[1],
                spike_fraction=float(expected[0].mean()), references=[])
    if case == "threshold":
        wrong = oracle(values, premature=True)
        info["premature_changes"] = int(np.count_nonzero(wrong[0] != expected[0]))
        if not info["premature_changes"]:
            raise ValueError("premature reset was not detected")
    if verify_module:
        info["snntorch_errors"] = check_snntorch(values, expected)
    args = values if device == "cpu" else transfer_tensors(values, device)
    source = root / (case + SUFFIX[target])
    with ExitStack() as stack:
        primary, info["intent"] = generate(target, args, source, stack)
        actual = checked(primary, expected, info["intent"])
        info["split"] = split_check(target, values, actual, source)
        del actual
        controls = []
        for config, call in variants(args, device):
            if call.close:
                stack.callback(call.close)
            row = dict(configuration=config)
            checked(call, expected, row)
            controls.append(call)
            info["references"].append(row)
        if len(controls) != 6:
            raise ValueError("expected six reference implementations")
        if measure and case in TIMED:
            search = info["selection"] = timing(controls, 3)
            winner = info["winner"] = min(range(len(controls)), key=lambda i: latency(search["rounds"][i]))
            info["comparison"] = timing([primary, controls[winner]], 6)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=DEVICES)
    parser.add_argument("--case", choices=SHAPES, action="append")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--verify-snntorch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.case and len(set(args.case)) != len(args.case):
        parser.error("specify each workload at most once")
    if args.target == "bangc":
        import torch_mlu  # noqa: F401
    if args.target == "mojo" and os.environ.get("INTENT_CPU_THREADS") != "8":
        parser.error("use INTENT_CPU_THREADS=8 and pin to eight cores")
    args.output.mkdir(parents=True, exist_ok=False)
    for case in args.case or SHAPES:
        info = run(args.target, case, args.output, not args.check_only, args.verify_snntorch)
        (args.output / (case + ".json")).write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        print(args.target, case, info["intent"]["max_abs_error"],
              results(info)["reference_over_generated"] if "comparison" in info else "checked",
              flush=True)


if __name__ == "__main__":
    main()

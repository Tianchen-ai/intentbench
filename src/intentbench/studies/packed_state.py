"""Paired measurements for the packed-state transfer protocol in docs/packed-state-study.md."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median

import numpy as np

from ..harness.devices import attach_device_call
from ..harness.timing import execute_timed_stages, has_contention, interleave_calls, tuning_window
from ..intent_examples import load_intent_examples
from ..model import Environment, Measurement, PreparedCall
from ..workloads._domain_common import transfer_tensors
from .packed_inputs import CASES, CHUNK, LENGTHS, SEED, check_tokens, identifiers, oracle, perturb, summarize, tokens


DEVICES = {"triton": "cuda:0", "cutile": "cuda:0", "bangc": "mlu", "mojo": "cpu"}
SUFFIX = {"triton": ".py", "cutile": ".py", "bangc": ".mlu", "mojo": ".mojo"}
BUDGET = 6


def host(x):
    return x.detach().cpu().numpy().copy() if hasattr(x, "detach") else np.array(x, copy=True)


def validate(actual, expected):
    if len(actual) != 2:
        raise ValueError("state passing must return every incoming state and the final state")
    errors = []
    for value, reference in zip(actual, expected, strict=True):
        if value.dtype != np.float32 or value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError("invalid or missing FP32 state")
        np.testing.assert_allclose(value, reference, atol=1e-5, rtol=1e-5)
        errors.append(float(np.max(np.abs(value - reference))))
    return errors


def generated(target, program, values, source):
    import intentdsl as I

    device = DEVICES[target]
    args = values if device == "cpu" else transfer_tensors(values, device)
    outputs = []
    for arg in (args[0], args[2]):
        if device == "cpu":
            outputs.append(np.full_like(arg, np.nan))
        else:
            import torch
            outputs.append(torch.full_like(arg, float("nan")))
    kernel = I.jit(program, backend=target, tuning={"budget": BUDGET})
    bound = kernel.prepare(*args, outputs=tuple(outputs))
    bound.compile()
    call = PreparedCall(bound.execute, bound.result, device=device, replayable=True)
    with tuning_window(device, call.metadata):
        bound.tune()
    report = bound.tuning_report()
    schedule = report["schedule"]
    if schedule["budget"] != BUDGET or not 1 <= len(schedule["entries"]) <= BUDGET:
        raise ValueError("invalid generated schedule budget")
    artifact = bound.artifact.data
    source.write_text(artifact["source"])
    plan = dict(author=program.name, source=source.name, schedule=schedule,
                launch=report["runtime_identity"], domain=artifact["domain"],
                resources=report.get("native_resources"))
    return attach_device_call(call, native_source=bound), plan


def native(values):
    from ..references.cuda_corpus import prepare

    device = DEVICES["triton"]
    args = (*transfer_tensors(values, device), CHUNK)
    call = prepare("triton", "mamba_state_passing", args, Environment(device=device))
    module = import_module("mamba_ssm.ops.triton.ssd_state_passing")
    if not Path(module.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1] / "references"):
        raise RuntimeError("expected the bundled state-passing reference")
    tuner = module._state_passing_fwd_kernel
    sizes = [config.kwargs["BLOCK_SIZE"] for config in tuner.configs]
    if sizes != [64, 128, 256, 512, 1024, 2048]:
        raise RuntimeError("unexpected reference configuration set")
    with tuning_window(device, call.metadata):
        with execute_timed_stages(call, Measurement(enabled=False)):
            pass
    return call, dict(author="mamba_ssm._state_passing_fwd", sizes=sizes,
                      block_size=tuner.best_config.kwargs["BLOCK_SIZE"])


def checked(call, expected, details):
    with execute_timed_stages(call, Measurement(enabled=False)):
        actual = tuple(host(x) for x in call.result())
    details["max_abs_error"] = validate(actual, expected)
    return actual


def max_change(a, b, cut):
    return max(float(np.abs(x - y).max(initial=0.)) for x, y in (
        (a[0][:, cut + 1:], b[0][:, cut + 1:]), (a[1], b[1])))


def leakage(target, program, values, actual, path):
    changed, cut = perturb(values)
    other, plan = generated(target, program, changed, path)
    try:
        observed = checked(other, oracle(changed), plan)
    finally:
        if other.close:
            other.close()
    difference = max_change(actual, observed, cut)
    control = max_change(oracle(values, ignore_ids=True), oracle(changed, ignore_ids=True), cut)
    if difference != 0. or control <= 1e-5:
        raise ValueError(f"restart check failed: changed={difference} control={control}")
    return dict(first_restart_chunk=cut, max_abs_change=difference, ignored_ids_change=control,
                perturbed=plan)


def timing(samples, calls, settings, useful_bytes, other_label):
    """Use the actual paired medians, including the interleaved placement control."""
    latency = median(r["median_ms"] for r in samples[0])
    clean = not any(has_contention(c.metadata) for c in calls)
    result = dict(settings=asdict(settings), rounds=samples,
                  contention=[c.metadata["contention"] for c in calls], clean=clean,
                  useful_bytes=useful_bytes, paired_with=other_label,
                  latency_ms=latency, useful_gbs=useful_bytes / latency / 1e6,
                  comparison_ms=median(r["median_ms"] for r in samples[1]))
    pairs = [(a["median_ms"], b["median_ms"]) for a, b in zip(*samples, strict=True)]
    if other_label == "ordinary":
        result["packed_over_ordinary"] = median(a / b for a, b in pairs) if clean else None
    elif other_label == "native":
        result["reference_over_generated"] = median(b / a for a, b in pairs) if clean else None
    return result


def measure(calls, records, other_label):
    gpu = calls[0].device.startswith("cuda")
    settings = (Measurement(method="cuda_graph", protocol="cuda_external", samples=50, warmup=25,
                            cache="flush", paired_rounds=6) if gpu else
                Measurement(samples=7, warmup_ms=25, cache="warm", paired_rounds=5))
    samples = interleave_calls(calls, settings)
    for i, record in enumerate(records):
        label = records[1-i]["placement"] if len(records) == 2 else other_label
        record["timing"] = timing(samples if not i else samples[::-1], calls if not i else calls[::-1],
                                  settings, record["useful_bytes"], label)


def prepare_case(target, chunks, data, placement, folder, stack):
    from ..fixtures.packed_state import packed_state_passing

    ids = identifiers(len(data.decay), placement)
    values = summarize(data, ids)
    expected = oracle(values)
    positions = check_tokens(data, ids, expected)
    useful = 2 * (values[0].nbytes + values[2].nbytes)
    info = dict(target=target, chunks=chunks, tokens=ids.size, placement=placement, seed=SEED + chunks,
                useful_bytes=useful, positions=positions, starts=(np.flatnonzero(np.diff(ids[0])) + 1).tolist())
    stem = f"{chunks}-{placement}"

    def source(arm):
        return folder / (stem + "-" + arm + SUFFIX[target])

    def own(call, plan):
        if call.close:
            stack.callback(call.close)
        return call, plan

    primary, info["packed"] = own(*generated(target, packed_state_passing, values, source("packed")))
    actual = checked(primary, expected, info["packed"])
    calls = [primary]
    other_label = None
    ordinary = placement == "ordinary"
    if not ordinary:
        info["leakage"] = leakage(target, packed_state_passing, values, actual, source("changed"))
    if ordinary:
        other, info["ordinary"] = own(*generated(
            target, load_intent_examples().state_passing, values[:3], source("ordinary")))
        other_label = "ordinary"
        checked(other, expected, info["ordinary"])
        calls.append(other)
    elif target in ("triton", "cutile"):
        other, info["native"] = own(*native(values))
        other_label = "native"
        checked(other, expected, info["native"])
        calls.append(other)
    return info, calls, other_label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=DEVICES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunks", required=True, type=int, choices=LENGTHS)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.target == "bangc":
        import torch_mlu  # Register the device before transferring the first input.
    args.output.mkdir(parents=True, exist_ok=True)
    # Pair both placements directly on devices with no matching upstream
    # implementation. They are equal-work inputs, not competing operators.
    layouts = CASES[:2]
    batches = [(n,) for n in layouts] if args.target in ("triton", "cutile") else [layouts]
    batches.append(("ordinary",))
    if args.chunks == LENGTHS[0]:
        batches.append(("stress",))
    data = tokens(args.chunks)
    for placements in batches:
        paths = [args.output / f"{args.chunks}-{n}.json" for n in placements]
        for path in paths:
            if path.exists():
                raise FileExistsError(path)
        if placements == ("stress",):
            data = tokens(args.chunks, last=17)
        with ExitStack() as stack:
            records, calls = [], []
            for name in placements:
                record, participants, other = prepare_case(
                    args.target, args.chunks, data, name, args.output, stack)
                records.append(record)
                calls.extend(participants)
            if not args.check_only and placements != ("stress",):
                measure(calls, records, other)
            for path, record in zip(paths, records, strict=True):
                path.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
                print(args.target, args.chunks, record["placement"], record["packed"]["max_abs_error"],
                      record.get("timing", {}).get("latency_ms"), flush=True)


if __name__ == "__main__":
    main()

"""Check six boundary conditions and time four vs. five outputs in pairs.

Run with python -m intentbench.studies.interval_observation. The large
profile uses the same complete inputs as the independent hand controls.
A cost ratio is time for five divided by time for four, never a speedup.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
from statistics import median

import numpy as np
from ..intent_examples import load_intent_examples
from ..harness.numerics import evaluate_outputs
from ..harness.timing import execute_timed_stages, has_contention, interleave_calls
from ..implementations.program import bind_definition
from ..model import Environment, Measurement
from ..workloads._domain_common import transfer_tensors
from ..workloads.streaming import reference


DEVICES = {"mojo": "cpu", "bangc": "mlu", "cutile": "cuda:0", "triton": "cuda:0"}
SHAPES = [(1, 1, 135, 257, 64), (2, 4, 257, 257, 64), (1, 4, 769, 769, 64),
          (1, 8, 1024, 1024, 64)]
SEED = 257


def inputs(shape):
    b, h, q, k, d = shape
    rng = np.random.default_rng(SEED)
    args = tuple(rng.standard_normal((b, h, n, d), dtype=np.float32).astype(np.float16)
                 for n in (q, k, k))
    if q != k:
        # Force new record maxima beyond the first segment.
        args[0][..., 0] = 8
        args[1][..., 0] = np.arange(k) // 16
    return (*args, 1.0 / d ** .5)


def distribution(args, dtype):
    q, k, _, scale = args
    scores = (q.astype(dtype) @ k.astype(dtype).swapaxes(-1, -2)) * scale
    future = np.arange(k.shape[-2])[None, :] > np.arange(q.shape[-2])[:, None]
    scores[..., future] = -np.inf
    exps = np.exp(scores - scores.max(-1, keepdims=True))
    return exps / exps.sum(-1, keepdims=True)


def numpy(x):
    return x.detach().cpu().numpy().copy() if hasattr(x, "detach") else np.array(x, copy=True)


def lowering_tokens(ir):
    """Static occurrences in this IR, including each distinct branch."""
    ops = Counter(re.findall(r'\b(?:cpu|dsa|block|triton_src|ct_src)\.[a-z0-9_]+', ir))
    return dict(sorted(ops.items()))


def inspect_lowering(backend, program, args, structures):
    """Compile for this device with the runtime's shape and target facts."""
    import intentdsl as I
    fixed = {family: {"candidate": value} for family, value in structures.items() if value}
    kernel = I.jit(program, backend=backend, configuration={"exits": {backend: {"decisions": fixed}}})
    boundary = {"mojo": "cpu@vectorized", "bangc": "dsa@supplied",
                "triton": "triton@fragments", "cutile": "cutile@fragments"}[backend]
    with kernel.compilation_target(*args) as cc:
        module = I.canonical_ir(program, by_members=True)
        ir = cc.compile(module, exit=backend, through=boundary, text=True).decode()
        _, trace = cc.compile_measured(module, exit=backend)
    changed = [e["implementation"] for e in trace["events"]
               if e.get("changed") and e["action"] == "pass"]
    if {d["family"]: d["structure"] for d in trace["decisions"]} != structures:
        raise ValueError("inspected lowering disagrees with measured schedule")
    return dict(boundary=boundary, ir_tokens=lowering_tokens(ir), changed_passes=changed)


def check(backend, program, args, expected, fp64, *, inspect=False):
    device = DEVICES[backend]
    env = Environment(device=device, options={"schedule_search": {"budget": 12}})
    args = (*args, True)
    call = bind_definition(program, backend, args, env, device, author_program=program.name)
    with execute_timed_stages(call, Measurement(enabled=False)):
        actual = tuple(numpy(x) for x in call.result())
        assert len(actual) == len(expected)
        for x, y in zip(actual, expected, strict=True):
            assert (x.shape, x.dtype) == (y.shape, y.dtype)
        verdict = evaluate_outputs(actual, expected, fp64, permissions=call.permissions(),
                                   sentinel_guard=call.sentinel_guard)
        if not verdict.passed:
            raise ValueError(verdict.summary)
        errors = [float(np.max(abs(x - y))) for x, y in zip(actual, fp64, strict=True)]
    report = call.tuning_report()
    evidence = dict(author=program.name, by_members=True,
                    launch=report["runtime_identity"], schedule=report.get("schedule"),
                    errors=errors, verdict=verdict.to_dict())
    if inspect:
        evidence["lowering"] = inspect_lowering(backend, program, args, report["runtime_identity"]["structures"])
    return call, actual, evidence


def experiment(backend, shape, measure):
    examples = load_intent_examples()
    q, k = shape[2:4]
    data = inputs(shape)
    expected = reference(None, data)
    gold = reference(None, data, high_precision=True)
    dense = distribution(data, np.float32)
    dense64 = distribution(data, np.float64)
    args = data if backend == "mojo" else transfer_tensors(data, DEVICES[backend])
    base, original, proof = check(backend, examples.attention_statistics, args, expected, gold, inspect=True)
    row = dict(target=backend, shape=shape, seed=SEED, original=proof, intervals=[])
    intervals = [(63, 63), (0, k), (q, k) if q < k else (q - 1, q),
                 (0, 65), (65, k), (47, 138)]
    for lo, hi in intervals:
        value = dense[..., lo:hi].sum(-1)
        full = dense64[..., lo:hi].sum(-1)
        augmented, out, result = check(
            backend, examples.interval_mass, (*args, lo, hi), (*expected, value), (*gold, full),
            inspect=(lo, hi) == (47, 138))
        p = out[-1]
        assert np.all(p[..., :lo] == 0)
        if hi == lo or lo >= q:
            assert np.all(p == 0)
        if lo == 0:
            np.testing.assert_allclose(p[..., :hi], 1., atol=1e-6, rtol=0)
        if (lo, hi) == (0, 65):
            prefix = p
        if (lo, hi) == (65, k):
            np.testing.assert_allclose(prefix + p, 1., atol=1e-6, rtol=0)
        result.update(interval=[lo, hi], changed=[int(np.count_nonzero(x != y))
                      for x, y in zip(original, out[:4], strict=True)])
        row["intervals"].append(result)
    if measure and q == k:
        row["measurement"] = compare(backend, base, augmented, lo, hi)
    return row


def compare(backend, base, augmented, lo, hi):
    gpu = DEVICES[backend].startswith("cuda")
    settings = (Measurement(method="cuda_graph", scope="operator", protocol="cuda_external",
                            cache="flush", paired_rounds=5, warmup=25, samples=50) if gpu
                else Measurement(paired_rounds=5, samples=7, warmup_ms=25, cache="warm"))
    calls = [base, augmented]
    rounds = interleave_calls(calls, settings)
    ratios = [b["median_ms"] / a["median_ms"] for a, b in zip(*rounds, strict=True)]
    return dict(settings=asdict(settings), interval=[lo, hi], rounds=rounds,
                contention=[c.metadata["contention"] for c in calls],
                cost_ratio=None if any(has_contention(c.metadata) for c in calls) else median(ratios))


def observation_control():
    """V's first feature is the indicator of the observed interval."""
    q, k, v, scale = inputs((1, 4, 257, 257, 64))
    lo, hi = 47, 138
    q.fill(0)
    q[..., 0] = 8
    k[..., 0] = 0
    k[:, (1, 3), 79, 0] = 6
    k[:, (2, 3), 192, 0] = 9
    v[..., 0] = 0
    v[..., lo:hi, 0] = 1
    return q, k, v, scale, lo, hi


def check_control(backend):
    """A whole-domain mask changes both normalization and the original output."""
    data = observation_control()
    lo, hi = data[-2:]
    expected = reference(None, data)
    gold = reference(None, data, high_precision=True)
    args = data if backend == "mojo" else transfer_tensors(data, DEVICES[backend])
    _, values, row = check(backend, load_intent_examples().interval_mass, args, expected, gold)
    # A local mask sees 91 equal keys among 257. The deliberately wrong
    # calculation normalizes just those keys, losing the other 166.
    p = distribution(data[:4], np.float64)[0, 0, -1]
    restricted = p[lo:hi] / p[lo:hi].sum()
    wrong_output = restricted @ data[2][0, 0, lo:hi, 0]
    observed = values[-1][0, 0, -1]
    np.testing.assert_allclose(observed, (hi - lo) / len(p), atol=1e-6, rtol=0)
    np.testing.assert_allclose(values[0][..., 0], values[-1], atol=.001, rtol=0)
    if abs(wrong_output - observed) < .5:
        raise ValueError("the interval control did not detect global renormalization")
    row.update(interval=[lo, hi], last_row_mass=values[-1][0, :, -1].tolist(),
               last_row_reference=gold[-1][0, :, -1].tolist(),
               invalid_global_mask_output=float(wrong_output))
    return row


def large(backend, shape):
    examples = load_intent_examples()
    data = inputs(shape)
    args = transfer_tensors(data, DEVICES[backend])
    n = shape[3]
    row = dict(target=backend, shape=shape, seed=SEED, intervals=[])
    for lo, hi in ((47, 138), (n // 4, 3 * n // 4)):
        observed = (*data, lo, hi)
        expected = reference(None, observed)
        gold = reference(None, observed, high_precision=True)
        if not row["intervals"]:
            base, original, row["original"] = check(
                backend, examples.attention_statistics, args, expected[:4], gold[:4], inspect=True)
        augmented, values, result = check(
            backend, examples.interval_mass, (*args, lo, hi), expected, gold, inspect=True)
        result.update(interval=[lo, hi], changed=[int(np.count_nonzero(x != y))
                      for x, y in zip(original, values[:4], strict=True)])
        result["measurement"] = compare(backend, base, augmented, lo, hi)
        row["intervals"].append(result)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=DEVICES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    if args.large and (args.check_only or not DEVICES[args.target].startswith("cuda")):
        parser.error("large paired observations require GPU timing")
    if args.target == "bangc":
        import torch_mlu  # register the device
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.large:
        with (args.output / "control.json").open("w") as file:
            json.dump(check_control(args.target), file, allow_nan=False, indent=2)
    shapes = [(4, 32, n, n, 128) for n in (4096, 4093)] if args.large else SHAPES
    for shape in shapes:
        row = (large(args.target, shape) if args.large
               else experiment(args.target, shape, not args.check_only))
        with (args.output / ("x".join(map(str, shape)) + ".json")).open("w") as file:
            json.dump(row, file, allow_nan=False, indent=2)
        measurements = row["intervals"] if args.large else [row]
        print(args.target, shape, len(row["intervals"]),
              [r.get("measurement", {}).get("cost_ratio") for r in measurements], flush=True)


if __name__ == "__main__":
    main()

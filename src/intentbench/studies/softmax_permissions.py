"""Measure the cost of numerical permissions at fixed GPU geometry on finite inputs."""

import argparse
import json
from pathlib import Path
from statistics import median

from ..harness.timing import has_contention, interleave_calls
from ..intent_examples import load_intent_examples
from ..model import Measurement, PreparedCall
from ..source_support import functional_launch, runtime_module
from ..workloads import submitted


POLICIES = (
    ("ordinary", False, "ieee"),
    ("signed_flush", False, "preserve-sign"),
    ("fast_ieee", True, "ieee"),
    ("fast_signed_flush", True, "preserve-sign"),
)


def summarize(records):
    """Do not combine trials or credit an arithmetic permission to a schedule."""
    by_name = {row["name"]: row for row in records}
    expected = {"tutorial", *(name for name, _, _ in POLICIES)}
    if set(by_name) != expected or len(records) != len(expected):
        raise ValueError("expected one tutorial and four arithmetic policies")
    base = by_name["ordinary"]
    for name, fast, denormal in POLICIES:
        row = by_name[name]
        if (row["fast_math"], row["denormal_fp_math"]) != (fast, denormal):
            raise ValueError("unexpected numerical permissions")
        if (row["grid"], row["launch"]) != (base["grid"], base["launch"]):
            raise ValueError("the launch changed between policies")
    if any(r["contended"] for r in records):
        return {"status": "contention"}
    times = {k: median(r["median_ms"] for r in v["rounds"]) for k, v in by_name.items()}
    return {k: dict(ms=t, ordinary_over_policy=times["ordinary"] / t,
                    tutorial_over_policy=times["tutorial"] / t) for k, t in times.items()}


def run(target, output):
    import intentdsl as I
    import numpy as np
    import torch

    capability = torch.cuda.get_device_capability()
    if capability not in ((9, 0), (12, 0)):
        raise ValueError("the fixed launch comparison requires SM90 or SM120")
    device = "cuda:0"
    name = "fused_softmax"
    spec = submitted.OPERATORS["triton"][name]
    program = load_intent_examples().softmax
    # A seed on a CUDA random kernel need not give the same values on
    # devices with different SM counts. Generate one portable host input.
    host = np.random.default_rng(0).standard_normal(spec.shape, dtype=np.float32)
    x = torch.from_numpy(host.astype(np.float16)).to(device)
    expected = torch.softmax(x.double(), dim=-1)
    if not torch.isfinite(x).all():
        raise ValueError("this study requires finite inputs")
    path = "triton/normalization/softmax/02-fused-softmax_runtime.py"
    tutorial = runtime_module(None, path, "softmax_tutorial").load_softmax()
    peer = functional_launch(lambda: tutorial(x))
    peer.device = device
    calls = [peer]
    records = [{"name": "tutorial"}]
    out = torch.empty_like(x)
    original = None

    def check(y):
        if y.dtype != x.dtype or y.shape != x.shape:
            raise ValueError("unexpected output type or shape")
        torch.testing.assert_close(y.double(), expected, atol=spec.atol, rtol=spec.rtol)
        return float((y.double() - expected).abs().max())

    peer.launch()
    records[0]["max_error"] = check(peer.result())
    # Use one output allocation across generated calls. Keep the same schedule
    # even when a different launch would be faster for one arithmetic mode.
    block = "levels/execution/block::ordered-owners"
    cfg = {"nodes": {"block": {"decisions": {block: {"candidate": "owners-1"}}}}}
    native = (dict(num_warps=8, num_stages=2 if capability == (9, 0) else 1)
              if target == "triton" else
              dict(num_ctas=1, num_worker_warps=8, occupancy=1, opt_level=3))
    for label, fast, denormal in POLICIES:
        jit = I.jit(program, backend=target, configuration=cfg, tuning="launch",
                    fast_math=fast, denormal_fp_math=denormal)
        prepared = jit.prepare(x, outputs=(out,))
        data = prepared.artifact.data
        row, = [r for r in data["rows"] if r["native"] == native]
        call = prepared.bind_row(row["id"])
        out.fill_(float("nan"))
        call.execute()
        y = call.result()
        if y.data_ptr() != out.data_ptr():
            raise ValueError("the bound output allocation changed")
        error = check(y)
        if original is None:
            original = y.clone()
        # Compare storage bits as well as mathematical error. Both quantities
        # are meaningful even when every implementation passes the tolerance.
        changed = int((y.view(torch.int16) != original.view(torch.int16)).sum())
        (output / f"{label}.py").write_text(data["source"])
        records.append(dict(name=label, grid=data["grid"], launch=row["native"],
                            fast_math=fast, denormal_fp_math=denormal,
                            changed_outputs=changed, max_error=error))
        calls.append(PreparedCall(call.execute, call.result, device=device, replayable=True))

    measurement = Measurement(method="cuda_graph", protocol="cuda_external", scope="operator",
                              cache="flush", warmup=15, samples=67, paired_rounds=8)
    rounds = interleave_calls(calls, measurement)
    for record, results, call in zip(records, rounds, calls, strict=True):
        record.update(rounds=results, contended=has_contention(call.metadata))
    summary = summarize(records)
    report = dict(device=torch.cuda.get_device_name(), capability=capability, target=target,
                  shape=list(x.shape), dtype=str(x.dtype), seed=0, input_generator="numpy.default_rng",
                  numpy=np.__version__, torch=torch.__version__, author=program.name,
                  reference=path, atol=spec.atol, rtol=spec.rtol, records=records, summary=summary)
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=("triton", "cutile"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    print(json.dumps(run(args.target, args.output), indent=2))


if __name__ == "__main__":
    main()

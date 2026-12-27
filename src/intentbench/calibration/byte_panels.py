"""Isolate K-loop service in an integer matrix microkernel at fixed traffic."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import triton
import triton.language as tl

from intentbench.harness import get_device_adapter, write_calibration_profile
from intentbench.harness.timing import _measurement_window, device_window


@triton.jit
def _chain(a, b, out, K: tl.constexpr, STEP: tl.constexpr, DESC: tl.constexpr):
    # Every CTA sees the same two read-only panels and publishes a private tile.
    i = tl.arange(0, 64)
    j = tl.arange(0, 64)
    acc = tl.full((64, 64), 0, tl.int32)
    for base in range(0, K, STEP):
        if DESC:
            lhs = a.load([0, base])
            rhs = b.load([base, 0])
        else:
            depth = base + tl.arange(0, STEP)
            lhs = tl.load(a + i[:, None] * K + depth[None, :])
            rhs = tl.load(b + depth[:, None] * 64 + j[None, :])
        acc = tl.dot(lhs, rhs, acc, out_dtype=tl.int32)
    tl.store(out + tl.program_id(0) * 4096 + i[:, None] * 64 + j[None, :], acc)


def jobs(device, sms):
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    gen = torch.Generator(device="cpu").manual_seed(430)
    for k in (1024, 4096):
        x = torch.randint(-128, 128, (64, k), dtype=torch.int8, generator=gen)
        y = torch.randint(-128, 128, (k, 64), dtype=torch.int8, generator=gen)
        ref = x.int() @ y.int()
        lhs, rhs = x.to(device), y.to(device)
        out = torch.empty((sms, 64, 64), device=device, dtype=torch.int32)
        for mode in ("pointer", "descriptor"):
            for step in (32, 64):
                a, b = lhs, rhs
                if mode == "descriptor":
                    a = TensorDescriptor.from_tensor(lhs, [64, step])
                    b = TensorDescriptor.from_tensor(rhs, [step, 64])

                def launch(a=a, b=b, out=out, k=k, step=step, mode=mode):
                    return _chain[(sms,)](a, b, out, k, step, mode == "descriptor",
                                          num_warps=4, num_stages=3)

                out.fill_(-(1 << 31))
                launch()
                torch.testing.assert_close(out.cpu(), ref.expand(sms, 64, 64), rtol=0, atol=0)
                yield f"{mode}_{k}_{step}", launch


def panel_slopes(raw):
    # Fit delta(K) = extra_panels * panel_ns + extra_ops * product_ns.
    # The residual includes operand service at high reuse. It is not a
    # peak matrix issue rate. Keep signed differences for diagnostics.
    result = {}
    extra = (4096 - 1024) // 32 - (4096 - 1024) // 64
    for mode in ("pointer", "descriptor"):
        times = [raw[f"{mode}_{k}_{step}"] for step in (32, 64) for k in (1024, 4096)]
        if not times[0] or any(not math.isfinite(x) or x <= 0 for row in times for x in row):
            raise ValueError("panel timings must be finite and positive")
        deltas = [(b - a, d - c) for a, b, c, d in zip(*times, strict=True)]
        result[f"byte_panel_{mode}"] = [(x - y) / extra for x, y in deltas]
        result[f"byte_product_{mode}"] = [
            (2*y - x) / (2*64*64*(4096 - 1024)) for x, y in deltas]
    return result


def run():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--profile", required=True)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    adapter = get_device_adapter("cuda")
    props = torch.cuda.get_device_properties(args.device)
    with torch.cuda.device(args.device):
        probes = list(jobs(args.device, props.multi_processor_count))
        raw = {}
        with device_window(args.device), _measurement_window(args.device, ()) as report:
            for key, fn in probes:
                raw[key] = adapter.time_microbenchmark(fn, device=args.device, warmup=1, samples=9)
    if report is not None:
        (root / "window.json").write_text(json.dumps(report, indent=2) + "\n")
    (root / "chains.json").write_text(json.dumps(raw, indent=2) + "\n")
    write_calibration_profile(
        root, args.profile, panel_slopes(raw), device=props.name,
        isa=f"sm{props.major}{props.minor}",
        toolchain=f"triton {triton.__version__} CUDA {torch.version.cuda}",
        conditions="shared INT8 operands, 64x64 INT32 output per CTA, grid equal to SM count, "
                   "4 warps, 3 stages, differential K=1024/4096 and steps 32/64, "
                   "one graph launch per sample, unmanaged clocks",
        benchmark_prefix="exits.triton.capabilities.byte_panels",
        unit_for=lambda name: "ns/op" if name.startswith("byte_product_") else "ns",
    )


if __name__ == "__main__":
    run()

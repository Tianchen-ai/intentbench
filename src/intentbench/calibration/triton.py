"""Triton CUDA exit calibration microkernels; timed via intentbench.harness CUDA adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from intentbench.harness import get_device_adapter, write_calibration_profile
from intentbench.harness.timing import _measurement_window, device_window
import triton
import triton.language as tl


@triton.jit
def traffic(x, sinks, S: tl.constexpr, WRITE: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    idx = (pid * B + tl.arange(0, B)) * S
    if WRITE:
        tl.store(x + idx, 1.0)
    else:
        v = tl.load(x + idx, volatile=True)
        tl.inline_asm_elementwise(
            "",
            constraints="=f,f",
            args=[v],
            dtype=tl.float32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def empty(sink):
    tl.store(sink, 0.0)


@triton.jit
def reused_read(x, BLOCKS: tl.constexpr, B: tl.constexpr):
    offsets = (tl.program_id(0) % BLOCKS) * B + tl.arange(0, B)
    data = tl.load(x + offsets, volatile=True)
    tl.inline_asm_elementwise("", constraints="=f,f", args=[data], dtype=tl.float32,
                              is_pure=False, pack=1)


def reuse_cases(cache_bytes):
    # Keep the same strides, launch geometry per pass and load type as
    # traffic(). Only change the number of independent CTAs and the extent
    # of the read-only storage they visit.
    shared, stream = 8 << 20, 1 << 30
    if not shared < cache_bytes < stream:
        raise ValueError("the cache must fit the shared footprint but not the stream")
    return (("read_1_single_pass_bw", shared, shared),
            ("read_1_reused_bw", shared, stream),
            ("read_1_stream_bw", stream, stream))


def measure_reuse(x, cache_bytes, device, elapsed, *, output=None):
    cases = reuse_cases(cache_bytes)
    if (x.element_size() != 4 or not x.is_contiguous() or
            x.numel() * 4 < max(c[1] for c in cases)):
        raise ValueError("the calibration buffer must cover the entire FP32 stream")
    width = 1024
    block_bytes = width * x.element_size()
    jobs = []
    for name, footprint, requested in cases:
        def launch(n=requested // block_bytes, blocks=footprint // block_bytes):
            return reused_read[(n,)](x, blocks, width)
        launch()
        jobs.append((name, requested, launch))
    data = {}
    with device_window(device), _measurement_window(device, ()) as report:
        for name, requested, launch in jobs:
            data[name] = [requested / ns for ns in elapsed(launch)]
    if output is not None and report is not None:
        (output / "window.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return data


def run() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--profile", required=True)
    p.add_argument("--reuse-only", action="store_true",
                   help="Measure repeated reads and two controls as a separate profile")
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)

    adapter = get_device_adapter("cuda")
    dev = torch.device(args.device)
    props = torch.cuda.get_device_properties(dev)
    (root / "cache.json").write_text(
        json.dumps({"bytes": props.L2_cache_size, "source": "CUDA L2 device property"}),
        encoding="utf-8",
    )
    x = torch.ones(1 << 28, device=dev)
    sinks = torch.empty(1 << 16, device=dev)

    def elapsed(fn):
        return adapter.time_microbenchmark(fn, device=args.device, warmup=1, samples=9)

    if args.reuse_only:
        data = measure_reuse(x, props.L2_cache_size, args.device, elapsed, output=root)
        write_calibration_profile(
            root, args.profile, data, device=props.name,
            isa=f"sm{props.major}{props.minor}",
            toolchain=f"triton {triton.__version__} CUDA {torch.version.cuda}",
            conditions="FP32 contiguous volatile reads, 1024 lanes per CTA, 8 MiB once, "
                       "8 MiB repeated 128 times, 1 GiB once, one graph launch per sample, "
                       f"unmanaged clocks, last level cache {props.L2_cache_size} bytes",
            benchmark_prefix="exits.triton.capabilities.reuse",
        )
        return

    data: dict[str, list[float]] = {}
    for tier, words in (("private", 16384), ("mid", 1 << 18), ("shared", 1 << 21), ("dram", x.numel())):
        for stride in (1, 16):
            n = words // stride
            for write in (False, True):
                ns = elapsed(lambda n=n, stride=stride, write=write: traffic[(n // 1024,)](x, sinks, stride, write, 1024))
                data[("write_" if write else "read_") + str(stride) + "_" + tier + "_bw"] = [
                    n * 4 / t for t in ns
                ]
    for op in ("read", "write"):
        for step in (1, 16):
            key = f"{op}_{step}"
            data[key] = data[f"{key}_dram_bw"]
    data["launch"] = elapsed(lambda: empty[(1,)](sinks))
    torch.cuda.synchronize(dev)
    data["sync"] = []
    for _ in range(9):
        t0 = time.perf_counter_ns()
        torch.cuda.synchronize(dev)
        data["sync"].append(float(time.perf_counter_ns() - t0))

    write_calibration_profile(
        root,
        args.profile,
        data,
        device=props.name,
        isa=f"sm{props.major}{props.minor}",
        toolchain=f"triton {triton.__version__} CUDA {torch.version.cuda}",
        conditions="one CUDA stream, 64 KiB, 1 MiB, 8 MiB, 1 GiB footprints, FP32 strides 1/16, graph events, idle stream for host sync; unmanaged clocks",
        benchmark_prefix="exits.triton.capabilities.calibrate",
    )


if __name__ == "__main__":
    run()

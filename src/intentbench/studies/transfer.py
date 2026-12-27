"""Compare equivalent public computations after independent numerical checks."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
import re
from statistics import median

import numpy as np

from ..harness.devices import attach_device_call
from ..harness.timing import execute_timed_stages, has_contention, interleave_calls, verify_rounds
from ..model import Measurement, PreparedCall
from .transfer_inputs import inputs, oracle, validate, SEED, SIZES, TIERS


DEVICE = {"mojo": "cpu", "rvv": "cpu", "bangc": "mlu", "triton": "cuda:0", "cutile": "cuda:0"}
SUFFIX = {"mojo": "mojo", "rvv": "c", "bangc": "mlu", "triton": "py", "cutile": "py"}
CONTROL_ONLY = {"column_pivots", "lu_factor"}


def definition(name):
    from importlib import import_module
    from ..intent_examples import load_intent_examples

    package = load_intent_examples()
    module = "elimination" if name in CONTROL_ONLY else "projections"
    return getattr(import_module(f".linalg.{module}", package.__name__), name)


def _device_array(a, device):
    if device == "cpu":
        return a
    import torch
    return torch.from_numpy(a).to(device)


def _prepare(launch, outputs, device):
    return attach_device_call(PreparedCall(launch, lambda: outputs, device=device, replayable=True))


def torch_reference(name, args, expected, device):
    """One vendor-backed eager implementation, including the full epilogue."""
    import torch

    x, *rest = [torch.from_numpy(a) if isinstance(a, np.ndarray) else a for a in args]
    out = torch.empty(expected[0].shape, dtype=x.dtype, device=x.device)
    if name in ("filter_bank", "image_features"):
        rank = x.ndim - 2
        weight, *bias = rest
        strides, zeros = [1] * rank, [0] * rank
        pads = [w // 2 for w in weight.shape[2:]]
        conv = torch.ops.aten.convolution.out

        def launch():
            conv(x, weight, bias[0] if bias else None, strides, pads, strides,
                 False, zeros, 1, out=out)
    elif name == "row_energy":
        scratch = torch.empty((len(x), rest[0].shape[1]), dtype=x.dtype, device=x.device)

        def launch():
            torch.mm(x, rest[0], out=scratch)
            scratch.square_()
            torch.sum(scratch, dim=1, out=out)
    else:
        transposed = (x if name == "gram_residual" else rest[0]).T
        scratch = torch.empty_like(rest[-1])
        scalar = out.view(())

        def launch():
            torch.mm(x, transposed, out=scratch)
            scratch.sub_(rest[-1]).abs_()
            torch.sum(scratch, dim=(0, 1), out=scalar)
    return _prepare(launch, (out,), device)


def _validate(call, expected, name):
    with execute_timed_stages(call, Measurement(enabled=False)):
        host = tuple(a.detach().cpu().numpy() if hasattr(a, "detach") else a for a in call.result())
        return validate(name, host, expected)


def _measure(calls, device):
    if device == "cpu":
        for call in calls:
            call.metadata["timing_boundary"] = "host_entry_preallocated"
        plan = Measurement(protocol="host_eager", method="host", scope="host_call",
                           cache="warm", paired_rounds=6, samples=7)
    elif device.startswith("cuda"):
        plan = Measurement(method="cuda_graph", protocol="cuda_external", cache="flush",
                           paired_rounds=6, samples=50, warmup=25)
    else:
        plan = Measurement(cache="warm", paired_rounds=6, samples=7, warmup=5)
    rounds = interleave_calls(calls, plan)
    return dict(settings=asdict(plan), rounds=rounds,
                clean=not any(has_contention(c.metadata) for c in calls),
                contention=[c.metadata.get("contention") for c in calls])


def _generated(target, name, args, expected, source, *, reuse=True):
    import intentdsl as I

    device = DEVICE[target]
    outputs = tuple(_device_array(np.full_like(a, np.nan if a.dtype.kind == "f" else -1), device)
                    for a in expected)
    options = {} if reuse else {"reuse_symmetric_products": False}
    config = {"exits": {target: {"options": options}}}
    program = definition(name)
    kernel = I.jit(program, backend=target, configuration=config, tuning=False)
    bound = kernel.prepare(*args, outputs=outputs)
    bound.compile()
    module = bound.artifact.data
    source.write_text(module["source"])
    plan = dict(source=source.name, grid=module.get("grid"),
                producer_grid=module.get("pre_stage", {}).get("grid"))
    if name == "gram_residual" and target in ("rvv", "mojo", "bangc"):
        # Inspect the same bound call. Do not infer the panel from a device name.
        phase = "dsa@supplied" if target == "bangc" else "cpu@vectorized"
        with kernel.compilation_target(*args, outputs=outputs) as compiler:
            ir = compiler.compile(I.canonical_ir(program), exit=target,
                                  through=phase, text=True).decode()
        m, k = args[0].shape
        plan.update(product_work(ir, target, m, k))
    elif name == "gram_residual" and plan["producer_grid"]:
        producer = module["pre_stage"]
        edge = producer["rows"]
        plan.update(products=math.prod(plan["producer_grid"]), panel=[edge, edge],
                    producer_launch=producer["native"])
    return _prepare(bound.execute, outputs, device), plan


def product_work(ir, target, m, k):
    if target == "bangc":
        operation, = (line for line in ir.splitlines() if '"dsa.panel_contract"' in line)
        attrs = dict(re.findall(r"(\w+) = (\d+) : i64", operation))
        h, w, depth = (int(attrs[key]) for key in ("rows", "columns", "depth"))
        cyclic = symmetric = "dsa.symmetric_product" in ir
    else:
        dims = re.search(r"cpu\.reduced_panel = array<i64: (\d+), (\d+), (\d+)>", ir)
        if not dims:
            raise ValueError("missing CPU projection panel")
        h, w, depth = map(int, dims.groups())
        symmetric = "cpu.symmetric_product" in ir
        cyclic = False
    if depth < k or min(h, w) < 1 or (symmetric and w % h):
        raise ValueError("invalid projection geometry")
    columns = (m + w - 1) // w

    def tiles(start):
        if cyclic:
            return (columns + 1) // 2 + (columns % 2 == 0 and start // w < columns // 2)
        return columns - (start // w if symmetric else 0)

    return dict(panel=[h, w, depth], products=sum(tiles(row) for row in range(0, m, h)))


def measure_case(target, name, tier, output, check_only):
    arrays = inputs(name, tier)
    expected = oracle(name, arrays)
    device = DEVICE[target]
    args = tuple(_device_array(a, device) for a in arrays)
    key = f"{name}-{tier}"
    source = output / f"{key}.{SUFFIX[target]}"
    actual, plan = _generated(target, name, args, expected, source)
    row = dict(target=target, program=name, tier=tier, seed=SEED, **plan,
               shapes=[a.shape for a in arrays], dtype="f32", policy="model")
    with ExitStack() as stack:
        def register(call):
            if call.close:
                stack.callback(call.close)
            return _validate(call, expected, name)

        row["generated_errors"] = register(actual)
        if target != "rvv" and name not in CONTROL_ONLY:
            reference = torch_reference(name, args, expected, device)
            row["reference_errors"] = register(reference)
            row["reference"] = "torch"
            if not check_only:
                row["comparison"] = _measure([actual, reference], device)
        if name == "gram_residual":
            control, other = _generated(target, name, args, expected,
                                        output / f"{key}-full.{SUFFIX[target]}", reuse=False)
            other["errors"] = register(control)
            if (other.get("panel") != plan.get("panel") or
                    other.get("producer_launch") != plan.get("producer_launch") or
                    not 0 < plan.get("products", 0) < other.get("products", 0)):
                raise ValueError("the symmetric and full schedules are not a valid control pair")
            row["full_grid"] = other
            if not check_only:
                row["reuse"] = _measure([actual, control], device)
    return row


def summarize(row, comparison="comparison"):
    report = row.get(comparison)
    if not report:
        return {"state": "checked"}
    if not report["clean"] or any(has_contention({"contention": d}) for d in report["contention"]):
        return {"state": "contended"}
    verify_rounds(report, 2, 6, 50 if row["target"] in ("triton", "cutile") else 7)
    generated, reference = report["rounds"]
    ratios = [r["median_ms"] / g["median_ms"] for r, g in zip(reference, generated, strict=True)]
    return dict(state="paired", generated_ms=median(r["median_ms"] for r in generated),
                reference_ms=median(r["median_ms"] for r in reference),
                reference_over_generated=median(ratios))


def environment(target):
    info = dict(target=target, python=platform.python_version(), numpy=np.__version__,
                architecture=platform.machine())
    if target in ("rvv", "mojo"):
        info["threads"] = int(os.environ.get("INTENT_CPU_THREADS", "1"))
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("model name", "uarch")):
                info["device"] = line.partition(":")[-1].strip()
                break
    if target != "rvv":
        import torch
        info["torch"] = str(torch.__version__)
        if target in ("cutile", "triton"):
            info.update(cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                        tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                        convolution_tf32=bool(torch.backends.cudnn.allow_tf32))
        if target == "bangc":
            import torch_mlu
            info.update(device=torch.mlu.get_device_name(0), torch_mlu=str(torch_mlu.__version__))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=DEVICE, required=True)
    parser.add_argument("--program", action="append", choices=SIZES)
    parser.add_argument("--tier", action="append", choices=TIERS)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.target == "bangc":
        import torch_mlu  # noqa: F401
    if args.target == "mojo":
        import torch
        workers = int(os.environ["INTENT_CPU_THREADS"])
        if len(os.sched_getaffinity(0)) != workers:
            parser.error("pin the process to INTENT_CPU_THREADS CPUs")
        torch.set_num_threads(workers)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "environment.json").write_text(json.dumps(environment(args.target), indent=2) + "\n")
    failures = []
    for name in args.program or SIZES:
        for tier in args.tier or TIERS:
            try:
                result = measure_case(args.target, name, tier, args.output, args.check_only)
                state = summarize(result)
                print(name, tier, state, flush=True)
                if "reuse" in result:
                    print("symmetric", tier, summarize(result, "reuse"), flush=True)
            except Exception as exc:
                result = dict(program=name, target=args.target, tier=tier, error=str(exc))
                failures.append(f"{name}/{tier}")
                print(name, tier, "FAILED", str(exc)[:280], flush=True)
            (args.output / f"{name}-{tier}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if failures:
        raise SystemExit("failed cases: " + ", ".join(failures))


if __name__ == "__main__":
    main()

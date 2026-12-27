"""Run a small set of unchanged study trials on the requested device."""
from copy import copy
from dataclasses import asdict
import json

from ..output import destination
from .matrix import DEVICES, run_matrix

TARGETS = {
    "H100": ("triton", "cutile"),
    "RTX 5090D": ("triton", "cutile"),
    "x86": ("mojo",),
    "MLU370": ("bangc",),
    "K1": ("rvv",),
    "RISC-V": ("rvv",),
}


def coordinates(model, target):
    """Select by study, name and tier. Inputs, seed, clocks and arms stay with Bench."""
    if model == "RISC-V":
        yield "historical", "causal_linear_attention_f32", "weft"
        yield "generalization", "causal_linear_attention_f32", "decomposition"
        yield "attribution", "causal_linear_attention_f32", "vector128"
        return
    if target == "rvv":
        yield "historical", "rms_norm", "ggml"
        yield "product", "weighted_rms_norm", "small"
        yield "correctness", "visible_prefix", "T65"
        yield "attribution", "dual-projection", "small"
        return
    if target in ("triton", "cutile"):
        yield "historical", "fused_softmax", "triton"
        yield "attribution", "causal-pipeline", "small"
    elif target == "mojo":
        yield "historical", "relu", "mojo"
        yield "attribution", "dual-projection", "small"
    else:
        yield "historical", "relu", "bangc"
        yield "attribution", "matrix-pipeline", "k128"
    yield "product", "softmax" if target in ("cutile", "mojo") else "relu", "small"
    yield "correctness", "visible_prefix", "T65"
    if target in ("triton", "mojo", "bangc"):
        yield "correctness", "linear_rescaling", "T64"
        yield "correctness", "linear_rescaling", "T65"
    yield "generalization", "gated_delta", "small"
    yield "tuning", "softmax", "small"


def representatives():
    from . import historical, product, revision

    index = {}
    for module, suite in ((historical, "historical"), (product, "product"), (revision, "revision")):
        for trial in module.trials():
            if trial.tier == "held_out":
                continue
            group = trial.family if suite == "revision" else suite
            key = (trial.device_model, trial.target, group, trial.name, trial.tier)
            if key in index:
                raise ValueError(f"ambiguous study identifier {key}")
            index[key] = (suite, trial)
    for model, targets in TARGETS.items():
        for target in targets:
            for group, name, tier in coordinates(model, target):
                key = (model if group == "historical" else None, target, group, name, tier)
                if key not in index:
                    raise ValueError(f"missing artifact trial {key}")
                suite, trial = index[key]
                yield model, suite, trial


def select(args, environment, implementations):
    if args.model not in TARGETS:
        raise ValueError("choose the artifact machine with --model")
    targets = set(args.target or ())
    for impl in implementations:
        if not impl.startswith("intent:"):
            raise ValueError("artifact participants are registered per trial")
        targets.add(impl.removeprefix("intent:"))
    supported = set(TARGETS[args.model])
    if targets - supported:
        raise ValueError(f"invalid artifact target for {args.model}")
    if args.variants or args.param or args.baseline:
        raise ValueError("artifact coordinates and baselines are fixed")
    device = environment.device.partition(":")[0]
    if not args.plan and device == "auto":
        raise ValueError("choose an explicit execution device")
    for model, suite, t in representatives():
        if model != args.model or targets and t.target not in targets:
            continue
        if device != "auto" and DEVICES[t.target] != device:
            continue
        if args.family and t.family not in args.family:
            continue
        if args.select and t.name not in args.select and t.workload not in args.select:
            continue
        if (args.case and t.case not in args.case) or (args.tier and t.tier not in args.tier):
            continue
        yield suite, t


def run_artifact(args, environment, measurement, implementations, oracle_environment):
    selected = list(select(args, environment, implementations))
    if not selected:
        raise ValueError("no artifact coordinates match the requested machine and filters")
    plan = [dict(suite=suite, trial=asdict(trial)) for suite, trial in selected]
    if args.plan:
        for item in plan:
            print(json.dumps(item))
        return 0
    root = destination(environment, "suites/artifact", args.output)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"artifact directory must be empty: {root}")
    manifest = dict(model=args.model, device=environment.device, threads=environment.threads,
                    seed=args.seed, check_only=args.check_only, check_reference=args.check_reference,
                    trials=plan, results={})
    index = root / "artifact.json"
    index.write_text(json.dumps(manifest, indent=2))
    failed = False
    for suite in ("historical", "product", "revision"):
        entries = [trial for group, trial in selected if group == suite]
        if not entries:
            continue
        current = copy(args)
        current.suite = suite
        current.output = root / suite
        current.artifact_model = args.model
        if suite != "historical":
            current.model = None
        code = run_matrix(current, entries, environment, measurement, implementations, oracle_environment)
        manifest["results"][suite] = dict(path=f"{suite}/results.json", exit_code=code)
        index.write_text(json.dumps(manifest, indent=2))
        failed |= bool(code)
    print(f"Artifact: {root}")
    return int(failed)

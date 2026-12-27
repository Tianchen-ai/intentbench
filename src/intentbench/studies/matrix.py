"""Resolve study coordinates to ordinary, independently executable Bench requests."""

from dataclasses import asdict, dataclass, field, replace
import json
import platform
from pathlib import Path

from ..output import destination
from ..request import RunRequest
from ..results import save
from ..service import run


DEVICES = {"triton": "cuda", "cutile": "cuda", "mojo": "cpu", "rvv": "cpu", "bangc": "mlu"}


def balanced_gpu_rounds(measurement, rounds):
    """Repeat complete order-reversed pairs without changing the per-arm protocol."""
    if type(rounds) is not int or rounds < measurement["paired_rounds"] or rounds % 2:
        raise ValueError("historical GPU comparisons require complete pairs of reversed rounds")
    return dict(measurement, paired_rounds=rounds)


@dataclass(frozen=True)
class Trial:
    family: str
    name: str
    workload: str
    case: str
    target: str
    tier: str
    parameters: dict = field(default_factory=dict)
    baseline: str | None = None
    check_only: bool = False
    implementations: tuple[str, ...] = ()
    options: dict = field(default_factory=dict)
    measurement: dict = field(default_factory=dict)
    seed: int | None = None
    device_model: str | None = None
    records: tuple[str, ...] = ()
    witness: tuple[int, ...] = ()
    configurations: dict = field(default_factory=dict)

    @property
    def path(self):
        root = Path(self.family)
        if self.device_model:
            root /= self.device_model.replace(" ", "_")
        return root / self.name / self.target / self.tier

    def request(self, args, environment, measurement, oracle_environment=None, root=None):
        options = {**environment.options, **self.options}
        if self.records and not self.configurations:
            # Retain the original structural budget and the two fixed
            # controls. Comparisons with wider search are separate trials.
            options.setdefault("schedule_search", "launch")
        if self.target == "mojo" and self.records and self.device_model == "x86":
            options["historical_cpu_wait"] = True
        env = replace(environment, options=options)
        if env.device == "cuda":
            # Send the same ordinal to direct launchers and registered providers.
            from ..exits import resolve_backend_device
            env = replace(env, device=resolve_backend_device(env))
        enabled = measurement.enabled and not self.check_only
        participants = self.implementations or tuple(self.configurations) or ("intent:" + self.target,)
        baseline = self.baseline if (enabled or getattr(args, "check_reference", False)) else None
        if baseline is not None and baseline not in participants:
            participants = (*participants, baseline)
        options = replace(measurement, **self.measurement, enabled=enabled)
        return RunRequest(
            self.workload, participants, env, options, baseline=baseline, cases=(self.case,),
            parameters=self.parameters, seed=args.seed if self.seed is None else self.seed,
            output=root / "cases" / self.path if root else None, timeout=args.timeout,
            oracle_environment=oracle_environment, configurations=self.configurations,
        )


def selection(args, trials, env, implementations):
    if args.variants or args.param or args.baseline:
        raise ValueError("study inputs and comparators are fixed. Use run WORKLOAD for exploratory settings")
    targets = set(args.target or ())
    for name in implementations:
        if not name.startswith("intent:") or name[7:] not in DEVICES:
            raise ValueError("use --target to filter study exits. References are registered per comparison")
        targets.add(name[7:])
    device = env.device.partition(":")[0]
    if getattr(args, "model", None) and args.suite != "historical":
        raise ValueError("--model selects historical rows. Use --target for the other studies")
    if not args.plan and device == "auto":
        raise ValueError("select a physical device explicitly for study execution")
    seen = set()
    for trial in trials:
        if targets and trial.target not in targets:
            continue
        if args.family and trial.family not in args.family:
            continue
        if args.select and trial.name not in args.select and trial.workload not in args.select:
            continue
        if args.case and trial.case not in args.case:
            continue
        if args.tier and trial.tier not in args.tier:
            continue
        if getattr(args, "model", None) and trial.device_model != args.model:
            continue
        if device != "auto" and DEVICES[trial.target] != device:
            continue
        # An explicit CPU target or model permits cross-planning on a
        # controller. An unqualified CPU plan describes the current host.
        cross_plan = args.plan and (targets or getattr(args, "model", None))
        if device == "cpu" and not cross_plan:
            if (platform.machine() == "riscv64") != (trial.target == "rvv"):
                continue
        if not args.plan and trial.device_model and not getattr(args, "model", None):
            raise ValueError("select the historical machine with --model")
        if trial.path in seen:
            raise ValueError(f"duplicate study coordinates: {trial.path}")
        seen.add(trial.path)
        rounds = getattr(args, "paired_rounds", 0)
        if rounds and args.suite == "historical" and trial.family == "gpu":
            trial = replace(trial, measurement=balanced_gpu_rounds(trial.measurement, rounds))
        yield trial
    if not seen:
        raise ValueError("no trials match the selected target, device and filters")


def detected_control(row, trial):
    """A failed launch, wrong shape or unrelated mismatch is not a counterexample."""
    if not trial.witness or not trial.check_only or row.get("status") != "numerical_failed":
        return False
    report = row.get("metadata", {}).get("numerical_verdict", {})
    leaves = report.get("leaves", [])
    outputs, *first = trial.witness
    if len(leaves) != outputs or [leaf.get("passed") for leaf in leaves] != [False] + [True] * (outputs - 1):
        return False
    bad = leaves[0]
    observed = bad.get("first_failure") or {}
    if bad.get("criterion") not in ("failed", "override_integer", "integer_exact") or observed.get("coordinates") != first:
        return False
    import math
    values = [observed.get(k) for k in ("compiled", "reference")]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return False
    from .revision import counterexample
    predicted = counterexample(trial.name, trial.case)
    return all(math.isclose(v, p, abs_tol=bad["atol"], rel_tol=bad["rtol"])
               for v, p in zip(values, predicted, strict=True))


def run_matrix(args, trials, environment, measurement, implementations, oracle_environment=None):
    selected = tuple(selection(args, trials, environment, implementations))
    source = getattr(args, "tuning_defaults", None)
    default_only = getattr(args, "tuning_default_only", False)
    if source is not None or default_only:
        if (args.suite != "revision" or not measurement.enabled or
                any(t.family != "tuning" for t in selected)):
            raise ValueError("split tuning requires only timed revision tuning trials")
    if args.plan:
        for trial in selected:
            # Configuration insertion order defines the factorial cells
            # and the initial participant order in the first paired round.
            print(json.dumps(asdict(trial)))
        return 0
    if any(t.tier == "held_out" for t in selected) and "held_out" not in (args.tier or ()):
        raise ValueError("reserve held-out trials until freeze and select them explicitly with --tier held_out")
    locked = {}
    if source is not None:
        from .tuning import load_defaults
        locked = load_defaults(source, selected)
    root = destination(environment, "suites/" + args.suite, args.output)
    # A suite writes its aggregate after each completed trial. Sharing this
    # directory with an earlier invocation would detach it from its cases.
    root.mkdir(parents=True, exist_ok=True)
    if (root / "results.json").exists():
        raise FileExistsError(f"Study output already contains results. Choose a new --output: {root}")
    (root / "cases").mkdir(exist_ok=False)
    rows, failed = [], False
    for index, trial in enumerate(selected, 1):
        request = trial.request(args, environment, measurement, oracle_environment, root)
        print(f"{index}/{len(selected)} {trial.path}", flush=True)
        tuning = None
        if trial.family == "tuning" and request.measurement.enabled:
            from .tuning import evaluate
            batch, tuning, complete = evaluate(trial, request, default_only=default_only,
                                               locked=locked.get(trial.path))
        else:
            outcome = run(request)
            batch = [row if isinstance(row, dict) else asdict(row) for row in outcome.results]
            complete = len(batch) == len(request.implementations) and (
                {r["implementation"] for r in batch} == set(request.implementations))
        effects = None
        if trial.family == "attribution" and request.measurement.enabled and len(trial.configurations) == 4:
            from .mechanisms import crossed_effects
            effects = crossed_effects(trial, batch)
            complete &= effects is not None
        for row in batch:
            row.setdefault("metadata", {})["study"] = {
                "suite": args.suite, "trial": asdict(trial), "record": str(request.output.relative_to(root)),
            }
            if tuning is not None:
                study = row["metadata"]["study"]
                study["tuning"] = tuning
                study["record"] += "/" + row["metadata"]["phase"]
            if effects is not None:
                row["metadata"]["study"]["paired_effects"] = effects
            if trial.family == "passes":
                sides = dict(zip(("off", "on"), trial.records, strict=True))
                arm = row["implementation"].partition("@")[2]
                row["metadata"]["study"]["historical_key"] = sides[arm]
            passed = row["status"] == "passed" and row["correctness"] == "passed"
            model = trial.device_model or getattr(args, "artifact_model", None)
            if passed and model in ("H100", "RTX 5090D", "MLU370"):
                actual = row["metadata"].get("device_name", "")
                if model.replace(" ", "") not in actual.replace(" ", ""):
                    raise ValueError(f"requested {model}, the worker reported {actual!r}")
            if request.measurement.enabled:
                passed = passed and bool(row.get("median_ms"))
                if request.baseline is not None:
                    passed = passed and bool(row.get("speedup"))
            if trial.witness:
                detected = detected_control(row, trial)
                row["metadata"]["study"]["control_detected"] = detected
                complete &= detected
            else:
                complete &= passed
        rows.extend(batch)
        failed |= not complete
        # The invocation can disable timing for an otherwise timed Trial.
        # Preserve the registered definition and record that choice separately.
        save(rows, root, command={"suite": args.suite, "planned": len(selected), "executed": index,
                                  "check_only": not measurement.enabled,
                                  "check_reference": bool(getattr(args, "check_reference", False))})
        label = "control detected" if trial.witness else "verified"
        print(label if complete else "incomplete", flush=True)
    print(f"Results: {root}")
    return int(failed)

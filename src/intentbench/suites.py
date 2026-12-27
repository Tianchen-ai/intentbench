"""Suites select registered requests; they do not own an execution path."""
from .exits import product_exits
from .output import destination
from .registry import workloads
from .request import RunRequest
from .results import save
from .service import run


def _named_suite(name, entries):
    """Return workload names for the artifact-facing logical suites.

    The classification is intentionally explicit and stable. Device suites are
    derived from the exit manifest below, while historical/product/revision are
    workload collections that remain meaningful when a device SDK is absent.
    """
    names = set()
    if name == "revision":
        from .studies.revision import trials
        return {entry.workload for entry in trials()}
    if name == "historical":
        from .studies.historical import trials
        return {entry.workload for entry in trials()}
    if name == "artifact":
        from .studies.artifact import representatives
        return {trial.workload for _, _, trial in representatives()}
    for workload_name, entry in entries.items():
        if name == "product":
            from .product_catalog import PRODUCT_WORKLOADS
            if workload_name in PRODUCT_WORKLOADS:
                names.add(workload_name)
    return names


def _build_suites(environment=None):
    exits = product_exits(environment)
    groups: dict[str, set[str]] = {}
    all_exits: set[str] = set()
    for name, spec in exits.items():
        all_exits.add(name)
        suite_key = "rvv" if name == "rvv" else "gpu" if spec.device_kind == "cuda" else spec.device_kind
        groups.setdefault(suite_key, set()).add(name)
    groups["all"] = all_exits
    entries = workloads()
    groups["inventory"] = set(entries)
    for logical in ("historical", "product", "revision", "artifact"):
        groups[logical] = _named_suite(logical, entries)
    return groups


def run_suite(args,environment,measurement,implementations,*,oracle_environment=None):
    if args.jobs != 1:
        raise ValueError("suite requests use serial device ownership; --jobs must be 1")
    if args.suite == "artifact":
        from .studies.artifact import run_artifact
        return run_artifact(args, environment, measurement, implementations, oracle_environment)
    if args.suite in ("historical", "product", "revision"):
        from .studies.matrix import run_matrix
        if args.suite == "historical":
            from .studies.historical import trials
        elif args.suite == "revision":
            from .studies.revision import trials
        else:
            from .studies.product import trials
        return run_matrix(args, trials(), environment, measurement, implementations, oracle_environment)
    if getattr(args, "plan", False):
        raise ValueError("--plan requires a registered study")
    suites = _build_suites(environment)
    selected_names = suites[args.suite]
    device_suite = args.suite in {"gpu", "cpu", "rvv", "mlu", "all"}
    if device_suite:
        target_names = {"intent:" + p for p in selected_names}
        selected = [entry for entry in workloads().values()
                    if any(t in entry.metadata["implementations"] for t in target_names)]
    else:
        target_names = None
        selected = [workloads()[name] for name in sorted(selected_names)]
    root = destination(environment,"suites/"+args.suite,args.output)
    rows = []
    variants = bool(getattr(args, "variants", False))
    for index,entry in enumerate(selected):
        item = entry.metadata
        if implementations:
            participants = implementations
        else:
            participants = tuple(name for name in item["implementations"]
                                 if target_names is None or name in target_names)
        baseline = args.baseline
        if variants and not implementations:
            if baseline is None:
                baseline = next((ref for ref in (entry.default_baseline, "torch", "inductor")
                                 if ref in item["implementations"]), None)
            if baseline is not None and baseline not in participants:
                participants = (baseline, *participants)
        outcome = run(RunRequest(item["name"],participants,environment,measurement,baseline,
            tuple(args.case or ()),{},args.seed,root/"cases"/item["name"],timeout=args.timeout,
            oracle_environment=oracle_environment, variants=variants))
        rows.extend(outcome.results)
        save(rows,root,command={"suite":args.suite})
        print(f"{index+1}/{len(selected)} {item['name']}",flush=True)
    return int(any((r.status if hasattr(r,"status") else r["status"]) not in {"passed","unchecked","unsupported"} for r in rows))

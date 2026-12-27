"""Human entrypoints over the same request service used by Python."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

def _assignment(text):
    key, separator, value = text.partition("=")
    if not key or not separator:
        raise ValueError("expected NAME=JSON")
    return key, json.loads(value)

def main(argv=None):
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if arguments[:2] == ["experiment", "replay"]:
        from .studies.replay import main as paired
        return paired(arguments[2:])
    if arguments[:2] == ["experiment","paper"]:
        from .experiment import paper
        return paper(arguments[2:])
    parser = argparse.ArgumentParser(prog="intentbench")
    commands = parser.add_subparsers(dest="command",required=True)
    listing = commands.add_parser("list",help="Discover registered workloads, programs and environments")
    listing.add_argument("--kind",choices=("workloads","implementations","programs","suites","environments"),default="workloads")
    listing.add_argument("--json",action="store_true")
    describe = commands.add_parser("describe")
    describe.add_argument("workload")
    environment = commands.add_parser("env")
    environment.add_argument("action",choices=("list","show"))
    environment.add_argument("name",nargs="?")
    comparison = commands.add_parser("compare")
    comparison.add_argument("before")
    comparison.add_argument("after")
    comparison.add_argument("--max-regression",type=float)
    report = commands.add_parser("report")
    report.add_argument("run")
    report.add_argument("--output",type=Path)
    artifact = commands.add_parser("artifact", help="Rebuild tables and figures from saved study results")
    artifact.add_argument("operation", choices=("rebuild",))
    artifact.add_argument("inputs", type=Path, nargs="+")
    artifact.add_argument("--output", type=Path, required=True)
    artifact.add_argument("--verify", action="store_true", help="Compare existing files with a fresh calculation")
    artifact.add_argument("--inventory", action="store_true",
                          help="Check current study bindings and list every coordinate including unrun trials")
    artifact.add_argument("--submission", type=Path,
                          help="Compare individual positions with the original study tables (implies --inventory)")
    validate = commands.add_parser("validate",help="Run correctness oracle on a captured --defer-oracle run directory")
    validate.add_argument("run",type=Path)
    validate.add_argument("--oracle-env",required=True)
    validate.add_argument("--timeout",type=float,default=None)
    experiment = commands.add_parser("experiment",help="Run a complete study")
    experiment.add_argument("protocol",choices=("paper", "replay"))
    run = commands.add_parser("run")
    run.add_argument("workload",nargs="?")
    run.add_argument("--suite",choices=("gpu","cpu","rvv","mlu","all",
                                         "historical","product","revision","artifact"))
    run.add_argument("--target", action="append", choices=("triton","cutile","mojo","rvv","bangc"),
                     help="Select a compiler exit in a registered study")
    run.add_argument("--model", choices=("H100", "RTX 5090D", "x86", "MLU370", "K1", "RISC-V"),
                     help="Select historical rows or the artifact profile for this device")
    run.add_argument("--family", action="append", help="Study group or algorithm family")
    run.add_argument("--select", action="append", help="Study task or workload name")
    run.add_argument("--tier", action="append", help="Size or validation layer")
    run.add_argument("--plan", action="store_true", help="Print resolved study requests without executing")
    tuning = run.add_mutually_exclusive_group()
    tuning.add_argument("--tuning-default-only", action="store_true",
                        help="Time and save only the default decision on tuning cases")
    tuning.add_argument("--tuning-defaults", type=Path, metavar="DIRECTORY",
                        help="Continue a saved default batch with enumeration and independent evaluation")
    run.add_argument("--check-reference", action="store_true", help="Also prepare the registered comparator in check-only mode")
    run.add_argument("--impl",action="append")
    run.add_argument("--baseline")
    run.add_argument("--case",action="append")
    run.add_argument("--variants", action="store_true",
                     help="Measure the primary case and its shape, rank and dtype probes")
    run.add_argument("--param",action="append",default=[])
    run.add_argument("--check-only",action="store_true")
    run.add_argument("--oracle-env",help="Run the existing correctness oracle on transported actual inputs/results")
    run.add_argument("--defer-oracle",action="store_true",help="Capture actual inputs and outputs under artifacts/oracle without running the oracle in-place")
    run.add_argument("--jobs",type=int,default=1)
    run.add_argument("--samples",type=int)
    run.add_argument("--paired-rounds",type=int,default=0,
                     help="Interleave prepared participants, with independent samples per round")
    run.add_argument("--warmup",type=int)
    run.add_argument("--fresh-compile-cache",action="store_true", help="isolate each case and implementation in a new worker and compiler cache")
    run.add_argument("--cache",choices=("flush","warm"),default="flush")
    run.add_argument("--throughput",choices=("tflops","gbps"))
    run.add_argument("--timing",choices=("auto","host","cuda_event","cuda_graph","native"),default="auto")
    run.add_argument("--scope",choices=("operator","host_call"),default="operator")
    check = commands.add_parser("check")
    check.add_argument("--suite",choices=("mainline",),default="mainline")
    check.add_argument("--backend",required=True,help="An explicit provider registered by the installed IntentDSL package")
    check.add_argument("--program",action="append")
    check.add_argument("--stage",choices=("source","native","run"),default="run")
    for command in (run,check):
        command.add_argument("--timeout",type=float,default=300)
        command.add_argument("--env")
        command.add_argument("--device")
        command.add_argument("--threads",type=int)
        command.add_argument("--seed",type=int,default=0)
        command.add_argument("--compiler")
        command.add_argument("--intent-root",type=Path,help="Verify an installed editable checkout; never modifies imports")
        command.add_argument("--option",action="append",default=[])
        command.add_argument("--output",type=Path)
        command.add_argument("--output-root",type=Path)
    args = parser.parse_args(arguments)
    if args.command == "artifact":
        from .studies.rebuild import rebuild
        files = rebuild(args.inputs, args.output, args.verify, inventory=args.inventory,
                        submission=args.submission)
        print("Verified" if args.verify else "Rebuilt", ", ".join(files))
        return 0
    from . import results
    if args.command == "describe":
        from .discovery import describe_workload
        print(json.dumps(describe_workload(args.workload),indent=2))
        return 0
    if args.command == "env":
        from .environments import list_environments,load_environment,describe_environment
        if args.action == "show" and not args.name:
            parser.error("env show requires a name")
        value = list_environments() if args.action == "list" else describe_environment(load_environment(args.name))
        print(json.dumps(value,indent=2))
        return 0
    if args.command == "list":
        from .discovery import list_workloads,describe_implementation
        if args.kind == "workloads":
            value = list_workloads()
        elif args.kind == "implementations":
            value = [describe_implementation(name) for name in sorted({name for row in list_workloads() for name in row["implementations"]})]
        elif args.kind == "programs":
            from .workloads.author_inputs import PROGRAM_DESCRIPTIONS
            value = [{"name":name,"description":description} for name,description in PROGRAM_DESCRIPTIONS.items()]
        elif args.kind == "environments":
            from .environments import list_environments
            value = list_environments()
        else:
            from .suites import _build_suites
            value = [{"name":name,"providers":sorted(providers)} for name,providers in _build_suites().items()]
        print(json.dumps(value,indent=2) if args.json else "\n".join(str(row) for row in value))
        return 0
    if args.command == "compare":
        changes = results.compare(results.read(args.before),results.read(args.after))
        print(results.comparison_table(changes))
        return int(args.max_regression is not None and any(r["speedup"] is not None and 1/r["speedup"]>1+args.max_regression for r in changes))
    if args.command == "report":
        path = Path(args.run)
        output = args.output or (path/"report.html" if path.is_dir() else path.with_suffix(".html"))
        results.write_html(results.read(path),output,source=path/"results.json" if path.is_dir() else path)
        print(output.resolve())
        return 0
    if args.command == "validate":
        from .environments import load_environment
        from .oracle import validate_run_directory
        outcome = validate_run_directory(args.run,load_environment(args.oracle_env),timeout=args.timeout)
        print(results.table(outcome.results))
        print(f"Results: {outcome.directory}")
        return outcome.exit_code
    from .environments import load_environment
    env = load_environment(args.env,device=args.device,threads=args.threads,compiler=args.compiler,
                           intent_root=args.intent_root,output_root=args.output_root,
                           options=dict(_assignment(item) for item in args.option))
    from .request import RunRequest
    from .service import run as execute
    from .model import Measurement
    if args.command == "check":
        from .workloads.author_inputs import PROGRAM_DESCRIPTIONS
        names = args.program or tuple(PROGRAM_DESCRIPTIONS)
        if set(names)-PROGRAM_DESCRIPTIONS.keys():
            parser.error("unknown program")
        code = 0
        for name in names:
            output = args.output/name if args.output else None
            outcome = execute(RunRequest(f"mainline/{args.backend}/{name}",("intent:"+args.backend,),
                environment=env,measurement=Measurement(enabled=False),output=output,seed=args.seed,
                kind="program",stage=args.stage,timeout=args.timeout))
            print(results.table(outcome.results),flush=True)
            print(f"Results: {outcome.directory}")
            code |= outcome.exit_code
        return code
    selected = tuple(name for group in args.impl or () for name in group.split(","))
    settings = Measurement(method=args.timing,samples=args.samples,warmup=args.warmup,scope=args.scope,
                           enabled=not args.check_only,cache=args.cache,fresh_compile_cache=args.fresh_compile_cache,
                           paired_rounds=args.paired_rounds,throughput=args.throughput)
    oracle_env = load_environment(args.oracle_env) if args.oracle_env else None
    if (args.tuning_defaults is not None or args.tuning_default_only) and (
            args.suite != "revision" or args.check_only):
        parser.error("split tuning requires a timed revision study")
    if args.suite:
        if args.workload:
            parser.error("choose a workload or a suite")
        if args.jobs != 1 and not args.check_only:
            parser.error("performance runs are serial")
        from .suites import run_suite
        return run_suite(args,env,settings,selected,oracle_environment=oracle_env)
    if args.plan or args.target or args.select or args.tier or args.family or args.model or args.check_reference:
        parser.error("study filters require --suite")
    if not args.workload or not selected:
        parser.error("run requires a workload and explicit --impl")
    outcome = execute(RunRequest(args.workload,selected,env,settings,args.baseline,
        tuple(args.case or ()),dict(_assignment(item) for item in args.param),args.seed,args.output,
        timeout=args.timeout,oracle_environment=oracle_env,defer_oracle=bool(args.defer_oracle),
        variants=args.variants))
    print(results.table(outcome.results))
    print(f"Results: {outcome.directory}")
    return outcome.exit_code

if __name__ == "__main__":
    raise SystemExit(main())

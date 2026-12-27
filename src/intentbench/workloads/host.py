"""Eager CPU workloads with the public entry point on both sides of the clock."""
from functools import partial
from importlib import import_module

from ..fixtures.algebra_specs import CASES as ALGEBRA
from ..fixtures.dynamics_specs import CASES as DYNAMICS
from ..fixtures.navigation_specs import CASES as NAVIGATION
from ..fixtures.structured_specs import CASES as STRUCTURED
from ..harness.numerics import ToleranceOverride
from ..model import Case, Implementation, Workload
from .submitted import coordinates, eager_launch, generated, Operator


GROUPS = {"algebra": ALGEBRA, "dynamics": DYNAMICS, "navigation": NAVIGATION, "structured": STRUCTURED}
TASKS = {k: group for group, table in GROUPS.items() for k in table}


def path(key):
    return "eager/" + key


def register(suite):
    from .semantics import declare

    for name, group in TASKS.items():
        _, _, dtype, _, _ = GROUPS[group][name]
        declare(path(name), dtype, dtypes=())
        suite.register(name=path(name), family="eager", argument=name,
                       factory="intentbench.workloads.host:build",
                       implementations=("intent:mojo", "torch"), default_baseline="torch",
                       oracle="intentbench.references." + group + ":evaluate")


def inputs(group, name, case, seed):
    import torch

    torch.manual_seed(seed)
    generators = import_module("intentbench.fixtures." + group + "_fixtures")
    return getattr(generators, name)()


def baseline(fn, parameters, case, data, env):
    from ..references import host_arithmetic
    module = "host_arithmetic" if hasattr(host_arithmetic, fn) else "pytorch_cpu"
    function = getattr(import_module("intentbench.references." + module), fn)
    call = eager_launch(partial(function, **parameters) if parameters else function, data)
    call.metadata.update(library="PyTorch CPU", reference_source="references/" + module + ".py",
                         reference_function=fn)
    return call


def check(group, name, case, data, *, ideal=False):
    return import_module("intentbench.references." + group).evaluate(name, data, ideal=ideal)


def limits(bounds):
    if isinstance(bounds, ToleranceOverride):
        return bounds
    if isinstance(bounds[0], (list, tuple)):
        return tuple(limits(row) for row in bounds)
    return ToleranceOverride(atol=bounds[0], rtol=bounds[1], allow_same_fallback=False,
                             reason="Per-output bound of the original eager comparison")


def build(name):
    group = TASKS[name]
    symbol, fn, dtype, bounds, parameters = GROUPS[group][name]
    case, exits = coordinates("mojo", name)
    if exits != ["mojo"]:
        raise ValueError(f"unexpected target for {name}")
    spec = Operator(symbol, dtype, (), 0.)
    return Workload(path(name), [Case(case)], partial(inputs, group, name), {
        "intent:mojo": Implementation("intent:mojo", partial(generated, spec, "mojo")),
        "torch": Implementation("torch", partial(baseline, fn, parameters)),
    }, family="eager", default_baseline="torch", oracle=partial(check, group, name),
        fp64_oracle=partial(check, group, name, ideal=True), tolerance=limits(bounds))

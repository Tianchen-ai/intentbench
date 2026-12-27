"""Pair projections over the same input. Compare only after the full epilogue."""
from functools import partial

import numpy as np

from ..exits import resolve_backend_device
from ..fixtures.projections import GEOMETRIES, SERIES, inputs, label
from ..harness.numerics import ToleranceOverride
from ..implementations.program import bind_definition
from ..intent_examples import load_intent_examples
from ..model import Case, Implementation, Workload
from ._domain_common import transfer_tensors


TARGETS = {"cuda": ("triton", "cutile"), "host": ("mojo",),
           "vector": ("rvv",), "device": ("bangc",)}


def register(suite):
    from .semantics import declare
    for name in TARGETS:
        path = "projections/" + name
        declare(path, "float16", batch="rows", reduction="depth", feature="columns", dtypes=())
        suite.register(name=path, argument=name, family="projections",
                       factory="intentbench.workloads.projections:build",
                       implementations=tuple("intent:" + t for t in TARGETS[name]),
                       oracle="intentbench.workloads.projections:oracle")


def oracle(case, data, *, ideal=False):
    x, a, b = data
    if isinstance(x, np.ndarray):
        wide = x.astype(np.float64)
        result = np.maximum(wide @ a.astype(np.float64), 0.) * (wide @ b.astype(np.float64))
        return result if ideal else result.astype(np.float16)
    wide = x.double()
    result = (wide @ a.double()).clamp_min(0.) * (wide @ b.double())
    return result if ideal else result.half()


def prepare(target, case, data, env):
    device = resolve_backend_device(env, target, is_intent_exit=True)
    fn = load_intent_examples(env).gated_dual_gemm
    if target == "mojo" and env.options.get("public_entry"):
        from .submitted import allocating_host_entry
        return allocating_host_entry(fn, data, env)
    args = transfer_tensors(data, device) if target == "bangc" else data
    return bind_definition(fn, target, args, env, device, author_program=fn.name)


def build(name):
    shapes = dict.fromkeys((GEOMETRIES[name], *SERIES.get(name, ())))
    cases = [Case(label(shape), dict(zip(("rows", "depth", "columns"), shape)))
             for shape in shapes]
    targets = {"intent:" + t: Implementation("intent:" + t, partial(prepare, t))
               for t in TARGETS[name]}
    return Workload("projections/" + name, cases, partial(inputs, name), targets,
                    family="projections", oracle=oracle, fp64_oracle=partial(oracle, ideal=True),
                    tolerance=ToleranceOverride(atol=.05, allow_same_fallback=False,
                                                reason="Full FP16 dual projection after FP32 sums"))

"""Training moments. Validate each updated statistic, activation and saved value."""
from functools import partial

import numpy as np

from ..exits import resolve_backend_device
from ..fixtures.training import arrays
from ..harness.numerics import ToleranceOverride
from ..implementations.program import bind_definition
from ..intent_examples import load_intent_examples
from ..model import Case, Implementation, PreparedCall, Workload
from .submitted import allocating_host_entry, eager_launch

TARGETS = {"cuda": ("triton", "cutile"), "eager": ("mojo",),
           "host": ("mojo",), "vector": ("rvv",), "device": ("bangc",)}


def register(suite):
    from .semantics import declare
    for name in TARGETS:
        path = "training/" + name
        declare(path, "float16", dtypes=())
        suite.register(name=path, argument=name, family="training",
                       factory="intentbench.workloads.training:build",
                       implementations=tuple(methods(name)),
                       oracle="intentbench.workloads.training:oracle")


def oracle(case, data, *, ideal=False):
    x, w, bias, mean, variance, eps, momentum = data
    if isinstance(x, np.ndarray):
        a = x.astype(np.float64)
        center = a.mean((0, 2))
        shifted = a - center[None, :, None]
        var = (shifted * shifted).mean((0, 2))
        inv = 1. / np.sqrt(var + eps)
    else:
        a = x.double()
        center = a.mean((0, 2))
        shifted = a - center[None, :, None]
        var = shifted.square().mean((0, 2))
        inv = (var + eps).rsqrt()
    y = shifted * (inv * w)[None, :, None] + bias[None, :, None]
    n = x.shape[0] * x.shape[2]
    new_mean = center * momentum + mean * (1. - momentum)
    new_variance = var * (momentum * n / (n - 1)) + variance * (1. - momentum)
    result = (new_mean, new_variance, y, center, inv)
    if ideal:
        return result
    if isinstance(x, np.ndarray):
        return tuple(z.astype(np.float16 if i == 2 else np.float32) for i, z in enumerate(result))
    return tuple(z.to(x.dtype) if i == 2 else z.float() for i, z in enumerate(result))


def prepare(backend, case, data, env):
    if backend == "torch":
        from ..references.pytorch_cpu import batch_norm_training
        mean, var = data[3].clone(), data[4].clone()
        call = eager_launch(batch_norm_training, (*data[:3], mean, var, *data[5:]))
        call.reset = lambda: (mean.copy_(data[3]), var.copy_(data[4]))
        return call
    if backend == "triton_source":
        from ..references.cuda_corpus import adapter
        from ..source_support import runtime_module
        module = runtime_module(None, adapter("triton", "flaggems_batch_norm_training"), "source_batch_norm")
        mean, var = data[3].clone(), data[4].clone()
        state = {}
        def launch():
            state["output"] = module.upstream((*data[:3], mean, var, *data[5:]))
        return PreparedCall(launch, lambda: (mean, var, *state["output"]), device=env.device,
                            reset=lambda: (mean.copy_(data[3]), var.copy_(data[4])),
                            metadata={"reference_function": "flaggems_batch_norm_training"})
    device = resolve_backend_device(env, backend, is_intent_exit=True)
    fn = load_intent_examples(env).batch_norm_training
    args = data
    if backend == "bangc":
        from ..harness import transfer_to_device
        args = tuple(transfer_to_device(x, device) if hasattr(x, "shape") else x for x in data)
    if case.name in ("eager", "host"):
        # Each arm owns its mutable arrays. Keep the seed tensors intact
        # even when both calls are prepared from a shared input tuple.
        args = (*data[:3], data[3].clone(), data[4].clone(), *data[5:])
        call = allocating_host_entry(fn, args, env)
        call.reset = lambda: (args[3].copy_(data[3]), args[4].copy_(data[4]))
    else:
        call = bind_definition(fn, backend, args, env, device,
                               author_program=fn.name, mutable_indices=(3, 4))
    # Intent returns all InOut and Out tensors in declaration order.
    return call


def methods(name):
    targets = {"intent:" + t: Implementation("intent:" + t, partial(prepare, t))
               for t in TARGETS[name]}
    if name == "cuda":
        targets["triton"] = Implementation("triton", partial(prepare, "triton_source"))
    if name == "eager":
        targets["torch"] = Implementation("torch", partial(prepare, "torch"))
    return targets


def build(name):
    def limit(i):
        if name == "cuda":
            atol, rtol = (.02, .01) if i == 2 else (.0001, .0001)
        else:
            atol, rtol = (.01 if i == 2 else .00002), 0.
        return ToleranceOverride(atol=atol, rtol=rtol, allow_same_fallback=False,
                                 reason="Training activation or FP32 running/saved statistic")
    return Workload("training/" + name, [Case(name)], arrays, methods(name),
                    family="training", oracle=oracle, fp64_oracle=partial(oracle, ideal=True),
                    tolerance=tuple(limit(i) for i in range(5)))

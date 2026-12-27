"""Historical causal attention workload on the current compiler.

This keeps the original single-head-family forward contract so the V2 compiler
is measured against the same mathematical workload as the paper baseline.  The
online fold workload remains separate for the new compositional experiment.
"""

import math
from functools import partial

import numpy as np

from ..exits import intent_implementation_names, resolve_backend_device
from ..harness import attach_device_call
from ..harness.numerics import ToleranceOverride
from ..implementations.program import bind_definition
from ..intent_examples import load_intent_examples
from ..model import Case, Implementation, UnsupportedSignature, Workload
from ..source_support import PACKAGE_ROOT, functional_launch, load_module
from ._domain_common import transfer_tensors

_FIELDS = ("batch", "heads", "queries", "keys", "depth")
_SHAPES = ((1, 1, 35, 257, 64), (1, 4, 257, 257, 64),
           (1, 8, 1024, 1024, 64), (4, 32, 4093, 4093, 128),
           (4, 32, 4096, 4096, 128))
_TUTORIAL = "triton/attention/fused/06-fused-attention_runtime.py"


def register(suite):
    suite.register(
        name="attention/forward", family="attention", argument="forward",
        factory="intentbench.workloads.attention_forward:build",
        implementations=[*intent_implementation_names(), "triton"],
        oracle="intentbench.workloads.attention_forward:reference",
        default_baseline="triton",
    )


def _inputs(case, seed):
    rng = np.random.default_rng(seed)
    b, h, q, k, d = (case.parameters[x] for x in _FIELDS)
    return (*(rng.standard_normal((b, h, length, d), dtype=np.float32).astype(np.float16)
              for length in (q, k, k)), 1.0 / math.sqrt(d))


def reference(case, inputs, *, high_precision=False):
    dtype = np.float64 if high_precision else np.float32
    q, k, v, scale = inputs
    out = np.empty((*q.shape[:-1], v.shape[-1]), dtype=dtype if high_precision else q.dtype)
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            keys = k[batch, head].astype(dtype)
            values = v[batch, head].astype(dtype)
            for start in range(0, q.shape[2], 256):
                stop = min(start + 256, q.shape[2])
                end = min(stop, keys.shape[0])
                rows = q[batch, head, start:stop].astype(dtype)
                scores = (rows @ keys[:end].T) * dtype(scale)
                scores[np.arange(end)[None, :] > np.arange(start, stop)[:, None]] = -np.inf
                scores -= scores.max(axis=1, keepdims=True)
                np.exp(scores, out=scores)
                scores /= scores.sum(axis=1, keepdims=True)
                out[batch, head, start:stop] = scores @ values[:end]
    return out


def _prepare(implementation, case, data, env):
    device = resolve_backend_device(env, implementation)
    if implementation.startswith("intent:"):
        definition = load_intent_examples(env).attention
        args = data if device == "cpu" else transfer_tensors(data, device)
        return bind_definition(definition, implementation.partition(":")[2], args,
                               env, device, author_program="attention_forward")
    if not device.startswith("cuda") or data[0].shape != data[1].shape or data[0].shape[2] % 128:
        raise UnsupportedSignature("The Triton tutorial requires square CUDA inputs aligned to 128 rows")
    import torch

    path = PACKAGE_ROOT / "references" / _TUTORIAL
    runtime = load_module(path, "intentbench_triton_flash_attention_forward")
    attention = runtime.load_attention()
    q, k, v, scale = transfer_tensors(data, device)
    warp_specialize = torch.cuda.get_device_capability(device)[0] == 10

    def forward():
        return attention(q, k, v, True, scale, warp_specialize)

    call = functional_launch(forward)
    call.device = device
    call.owners = (q, k, v)
    source = path.with_name("06-fused-attention.py")
    call.metadata.update(reference=source.name, warp_specialize=warp_specialize,
                         auxiliary_store="FP32 row statistics")

    def compile_reference():
        forward()
        tuner = attention.__self__.forward.__globals__["_attn_fwd"]
        if tuner.best_config is None:
            raise RuntimeError("Triton attention did not select a launch configuration")
        call.metadata["selected_configuration"] = str(tuner.best_config)

    call.compile = compile_reference
    return attach_device_call(call)


def build(name="forward"):
    implementations = {
        key: Implementation(key, partial(_prepare, key))
        for key in [*intent_implementation_names(), "triton"]
    }
    cases = [Case("x".join(map(str, shape)), dict(zip(_FIELDS, shape))) for shape in _SHAPES]
    return Workload(
        "attention/forward", cases, _inputs, implementations, family="attention",
        oracle=reference, fp64_oracle=partial(reference, high_precision=True),
        default_baseline="triton",
        tolerance=ToleranceOverride(atol=0.02, rtol=0.02, allow_same_fallback=False,
                                    reason="FP16 probability and output rounding with FP32 accumulation"),
    )

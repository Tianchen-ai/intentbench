"""Segmented programs and independent mathematical references.

The oracle evaluates the unsplit distribution. Block boundaries and the
online recurrence appear only in the authored programs and their lowerings.
"""
from functools import lru_cache, partial
from importlib import import_module
import math
import numpy as np

from ..exits import intent_implementation_names, resolve_backend_device
from ..harness import attach_device_call
from ..implementations.program import bind_definition
from ..intent_examples import load_intent_examples
from ..model import Case, Implementation, Workload
from ..providers._common import attach_inductor_warmup
from ..source_support import functional_launch
from ._domain_common import transfer_tensors

_ROWS = [(17, 37), (512, 4093), (512, 4096), (512, 4097), (384, 6143),
         (384, 8192), (384, 8195), (96, 24577), (64, 32771)]
_HEADS = [(1, 1, 35, 257, 64), (2, 3, 65, 129, 64), (2, 4, 257, 257, 64),
          (1, 4, 769, 769, 64),
          (1, 4, 512, 512, 128), (1, 8, 1024, 1024, 64), (2, 8, 2048, 2048, 128),
          (2, 8, 4096, 4096, 128), (4, 32, 2048, 2048, 128),
          (1, 8, 1023, 1023, 128), (1, 8, 1537, 1537, 128), (2, 16, 2051, 2051, 128),
          (2, 16, 3071, 3071, 128), (3, 24, 2303, 2303, 128), (7, 16, 3581, 3581, 128),
          (4, 32, 4093, 4093, 128), (4, 32, 4096, 4096, 128)]


ATTENTION_OUTPUTS = {
    "online_attention": (0,),
    "attention_entropy": (0, 1),
    "attention_power": (0, 2),
    "attention_statistics": (0, 1, 2, 3),
}
OBSERVABLES = {**ATTENTION_OUTPUTS, "interval_mass": (0, 1, 2, 3, 4)}


def _implementations(name):
    common = [*intent_implementation_names(), "torch"]
    if name == "row_entropy":
        return common + ["inductor", "inductor:log_softmax"]
    if name in OBSERVABLES and len(OBSERVABLES[name]) > 1:
        return common + ["inductor", "triton:joint", "triton:joint-fixed",
                         "flash:split", "flash:split-fixed"]
    return common


def register(suite):
    for program in ("row_entropy", *OBSERVABLES):
        suite.register(name="streaming/" + program, family="streaming",
                       factory="intentbench.workloads.streaming:build", argument=program,
                       implementations=_implementations(program),
                       oracle="intentbench.workloads.streaming:_visible_reference",
                       default_baseline="torch")


def _cases(name):
    shapes = _ROWS if name == "row_entropy" else _HEADS
    fields = ("rows", "columns") if name == "row_entropy" else ("batch", "heads", "queries", "keys", "depth")
    if name == "interval_mass":
        return [Case("x".join(map(str, shape)) + "-" + tag,
                     dict(zip(fields, shape), lo=lo, hi=hi))
                for shape in ((1, 1, 135, 257, 64), (4, 32, 4096, 4096, 128),
                              (4, 32, 4093, 4093, 128))
                for tag, lo, hi in (("short", 47, 138), ("long", shape[3] // 4, 3 * shape[3] // 4))]
    return [Case("x".join(map(str, shape)), dict(zip(fields, shape))) for shape in shapes]


def _inputs(name, case, seed):
    rng = np.random.default_rng(seed)
    p = case.parameters
    if name == "row_entropy":
        return (rng.standard_normal((p["rows"], p["columns"]), dtype=np.float32),)
    b, h, q, k, d = p["batch"], p["heads"], p["queries"], p["keys"], p["depth"]
    bounds = (p["lo"], p["hi"]) if name == "interval_mass" else ()
    return (*(rng.standard_normal((b, h, length, d), dtype=np.float32).astype(np.float16)
              for length in (q, k, k)), 1.0 / math.sqrt(d), *bounds)


def _entropy(x):
    centered = x - x.amax(-1, keepdim=True)
    weights = centered.exp()
    mass = weights.sum(-1)
    return mass.log() - (weights * centered).sum(-1) / mass


def _log_probability_entropy(x):
    logp = x.log_softmax(dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


@lru_cache(maxsize=None)
def _static(function):
    import torch
    return torch.compile(function, backend="inductor", fullgraph=True, dynamic=False)


def _statistics(q, k, v, scale, *interval, outputs=(0, 1, 2, 3)):
    import torch
    if outputs == (0,):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=scale)
    # Bound intermediate storage for the full-size runs. Every query retains
    # the entire key domain. Never compute the unrequested extra statistics.
    group = max(1, (1 << 26) // (q.size(-2) * k.size(-2)))
    if q.ndim == 4 and q.size(0) * q.size(1) > group:
        parts = [_statistics(a, b, c, scale, *interval, outputs=outputs)
                 for a, b, c in zip(*(x.flatten(0, 1).split(group) for x in (q, k, v)), strict=True)]
        return tuple(torch.cat(leaves).unflatten(0, q.shape[:2])
                     for leaves in zip(*parts, strict=True))
    scores = (q.float() @ k.float().transpose(-1, -2)) * scale
    rows = torch.arange(q.shape[-2], device=q.device)
    cols = torch.arange(k.shape[-2], device=q.device)
    keep = cols[None, :] <= rows[:, None]
    logits = scores.masked_fill(~keep, -torch.inf)
    probabilities = torch.softmax(logits, dim=-1)
    result = [(probabilities @ v.float()).to(v.dtype)]
    if 1 in outputs:
        logp = torch.log_softmax(logits, dim=-1).masked_fill(~keep, 0)
        result.append(-(probabilities * logp).sum(-1))
    if 2 in outputs:
        squared = probabilities.square()
        result.append(squared.sum(-1))
        if 3 in outputs:
            result.append((squared * probabilities).sum(-1))
    if 4 in outputs:
        lo, hi = interval
        result.append(probabilities[..., lo:hi].sum(-1))
    return tuple(result)


def reference(case, inputs, *, high_precision=False):
    """Use the direct log partition function in independent NumPy arithmetic."""
    if len(inputs) in (4, 6) and inputs[0].ndim == 4:
        b, h, q, _ = inputs[0].shape
        # Bound the live (head, query, key) temporaries independently of
        # batch and head count. Only independent heads are partitioned.
        group = max(1, (1 << 22) // (min(q, 128) * inputs[1].shape[-2]))
        if b * h > group:
            xs = [a.reshape(b * h, *a.shape[2:]) for a in inputs[:3]]
            for start in range(0, b * h, group):
                chunk = tuple(a[start:start+group] for a in xs) + tuple(inputs[3:])
                values = reference(case, chunk, high_precision=high_precision)
                if start == 0:
                    out = [np.empty((b*h, *a.shape[1:]), dtype=a.dtype) for a in values]
                for array, part in zip(out, values, strict=True):
                    array[start:start+group] = part
            return tuple(a.reshape(b, h, *a.shape[1:]) for a in out)
    dtype = np.float64 if high_precision else np.float32
    x = np.asarray(inputs[0], dtype=dtype)
    if len(inputs) == 1:
        shifted = x - x.max(-1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
        return -(np.exp(logp) * logp).sum(-1)
    k, v = (np.asarray(t, dtype=dtype) for t in inputs[1:3])
    scale = dtype(inputs[3])
    outputs = [np.empty((*x.shape[:-1], v.shape[-1]), dtype=dtype)] + [
        np.empty(x.shape[:-1], dtype=dtype) for _ in range(4 if len(inputs) == 6 else 3)]
    # Keep every visible key. A rectangular prefix excludes only columns
    # strictly beyond the last query in this panel. Its diagonal still uses
    # the direct dense mask, independent of the segmented implementation.
    # Omitted zero weights would still multiply nonfinite payloads.
    # Preserve this behavior for special-value validation.
    finite_payload = np.isfinite(v).all()
    for start in range(0, x.shape[-2], 128):
        stop = min(start + 128, x.shape[-2])
        rows = np.arange(start, stop)
        end = min(stop, k.shape[-2]) if finite_payload else k.shape[-2]
        positions = np.arange(end)
        keep = rows[:, None] >= positions[None, :]
        scores = (x[..., start:stop, :] @ k[..., :end, :].swapaxes(-1, -2)) * scale
        valid = np.where(keep, scores, -np.inf)
        shifted = valid - valid.max(-1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
        p = np.exp(logp)
        outputs[0][..., start:stop, :] = p @ v[..., :end, :]
        outputs[1][..., start:stop] = -(p * np.where(keep, logp, 0)).sum(-1)
        square = p * p
        outputs[2][..., start:stop] = square.sum(-1)
        outputs[3][..., start:stop] = (square * p).sum(-1)
        if len(inputs) == 6:
            lo, hi = inputs[4:]
            outputs[4][..., start:stop] = p[..., (positions >= lo) & (positions < hi)].sum(-1)
    if not high_precision:
        outputs[0] = outputs[0].astype(inputs[0].dtype)
    return tuple(outputs)


def _prepare(name, implementation, case, data, env):
    is_compiled = implementation.startswith("intent:")
    device = resolve_backend_device(env, implementation if is_compiled else None)
    # The Torch compositions allocate their outputs in Python. Compare them
    # to the complete public entry with the same allocation boundary.
    if device == "cpu" and env.options.get("eager_statistics"):
        import torch
        from .submitted import Operator, eager_launch, generated
        torch.set_num_threads(env.threads)
        args = transfer_tensors(data, device)
        if implementation == "intent:mojo":
            return generated(Operator(name, "float16", (), 0.), "mojo", case, args, env)
        if implementation != "torch":
            raise ValueError("eager statistics compare the public Mojo and Torch entries")
        return eager_launch(partial(_statistics, outputs=OBSERVABLES[name]), args)
    if is_compiled:
        examples = load_intent_examples(env)
        path = {"row_entropy": "reductions.entropy", "online_attention": "attention.online",
                "interval_mass": "attention.interval_mass"}.get(
            name, "attention.statistics")
        definition = getattr(import_module(f".{path}", examples.__name__), name)
        args = data if device == "cpu" else transfer_tensors(data, device)
        # The equal-output controls have bounded finite inputs. Their
        # author uses the predicate itself to define segment presence.
        validity = {}
        if env.options.get("by_members"):
            if name not in OBSERVABLES or name == "online_attention":
                raise ValueError("membership control requires a statistic")
            args = (*args, True)
            validity = {"by_members": True}
        return bind_definition(definition, implementation.partition(":")[2], args,
                               env, device, author_program=name, extra_metadata=validity)
    import torch
    if device == "cpu":
        torch.set_num_threads(env.threads)
    args = transfer_tensors(data, device)
    if implementation.startswith(("triton:", "flash:")):
        from ..references.attention_statistics import prepare
        return prepare(args, split=implementation.startswith("flash:"),
                       tune=not implementation.endswith("-fixed"), outputs=OBSERVABLES[name])
    function = _entropy if name == "row_entropy" else _statistics
    if name in OBSERVABLES and name != "attention_statistics":
        function = partial(_statistics, outputs=OBSERVABLES[name])
    if implementation == "inductor":
        function = _static(function)
    if implementation == "inductor:log_softmax":
        function = _static(_log_probability_entropy)
    call = functional_launch(lambda: function(*args))
    call.device = device
    call.owners = args
    call.metadata.update(author_program=name, reference=implementation)
    if implementation.startswith("inductor"):
        call.metadata.update(fullgraph=True, dynamic=False)
        call = attach_inductor_warmup(call)
    return attach_device_call(call)


def _visible_reference(name, case, inputs, *, high_precision=False):
    result = reference(case, inputs, high_precision=high_precision)
    if name == "row_entropy":
        return result
    chosen = tuple(result[i] for i in OBSERVABLES[name])
    return chosen[0] if len(chosen) == 1 else chosen


def build(name):
    implementations = {
        impl: Implementation(impl, partial(_prepare, name, impl))
        for impl in _implementations(name)
    }
    return Workload("streaming/" + name, _cases(name), partial(_inputs, name),
                    implementations, oracle=partial(_visible_reference, name), family="streaming",
                    fp64_oracle=partial(_visible_reference, name, high_precision=True),
                    default_baseline="torch")

"""Complete recurrent and chunked evaluations of the same gated update."""
from functools import partial

import numpy as np

from ..exits import resolve_backend_device
from ..harness.numerics import ToleranceOverride
from ..implementations.program import bind_definition
from ..intent_examples import load_intent_examples
from ..model import Case, Implementation, Workload
from ._domain_common import transfer_tensors

LENGTHS = {"small": 128, "medium": 512, "large": 2048, "tail": 129}
TARGETS = ("triton", "cutile", "mojo", "bangc")
AUTHORS = ("gated_delta", "chunk_gated_delta")
PATH = "decomposition/gated_delta"
APPLICATION_TARGETS = ("triton", "cutile")
# The first two arms retain the original paired author labels.
APPLICATION_ARMS = (
    ("fp32", False, False),
    ("bf16", True, True),
    ("fp32-beta-first", False, True),
    ("bf16-decay-first", True, False),
)


def participants(target):
    return tuple(f"intent:{target}@{fn}" for fn in AUTHORS)


def application_pair(target):
    if target not in APPLICATION_TARGETS:
        raise ValueError("The RHS precision comparison is registered for CUDA only")
    return tuple(f"intent:{target}@chunk-apply-{label}" for label, _, _ in APPLICATION_ARMS)


def register(suite):
    from .semantics import declare
    declare(PATH, "bfloat16", reduction="length", dtypes=())
    suite.register(name=PATH, family="decomposition", argument="gated_delta",
                   factory="intentbench.workloads.decomposition:build",
                   implementations=tuple(p for t in TARGETS for p in participants(t)) +
                   tuple(p for t in APPLICATION_TARGETS for p in application_pair(t)),
                   oracle="intentbench.workloads.decomposition:reference")


def inputs(case, seed):
    import torch
    rng = np.random.Generator(np.random.PCG64(seed))
    shape = (2, case.parameters["length"], 8, 128)
    def bf(x):
        return torch.from_numpy(x.astype(np.float32)).bfloat16()

    q, k, v = (bf(rng.standard_normal(shape) * .1) for _ in range(3))
    gate = bf(-rng.random(shape[:-1]) * .5)
    beta = bf(1 / (1 + np.exp(-rng.standard_normal(shape[:-1]))))
    return q, k, v, gate, beta, shape[-1] ** -.5


def reference(case, data, *, high_precision=False):
    import torch
    q, k, v, gate, beta, scale = data
    batch, length, heads, width = q.shape
    # FP64 serial recurrence, independent of the blocked triangular solve.
    def series(x):
        return x.transpose(0, 1).double().reshape(length, batch * heads, -1).contiguous()

    q, k, v, gate, beta = map(series, (q, k, v, gate, beta))
    state = torch.zeros(batch * heads, width, v.shape[-1], dtype=torch.float64)
    output = torch.empty_like(v)
    for t in range(length):
        state.mul_(gate[t].exp().unsqueeze(-1))
        residual = (v[t] - torch.bmm(k[t, :, None], state).squeeze(1)) * beta[t]
        state.baddbmm_(k[t, :, :, None], residual[:, None, :])
        output[t] = torch.bmm(q[t, :, None], state).squeeze(1) * scale
    output = output.view(length, batch, heads, -1).transpose(0, 1)
    state = state.view(batch, heads, width, -1)
    return (output, state) if high_precision else (output.bfloat16(), state.float())


def prepare(target, symbol, case, data, env):
    definition = getattr(load_intent_examples(env), symbol)
    device = resolve_backend_device(env, target, is_intent_exit=True)
    return bind_definition(definition, target, transfer_tensors(data, device),
                           env, device, author_program=symbol)


def application_options(narrow, beta_first):
    return dict(span=64, bf16_application=narrow, inverse_accumulator="fp32",
                application_inputs="bf16" if narrow else "fp32", beta_first=beta_first,
                key_rhs_order="(key * beta) * decay" if beta_first else "beta * (key * decay)")


def prepare_application(target, narrow, beta_first, case, data, env):
    definition = load_intent_examples(env).chunk_gated_delta
    device = resolve_backend_device(env, target, is_intent_exit=True)
    options = application_options(narrow, beta_first)
    args = (*transfer_tensors(data, device), options["span"], narrow, beta_first)
    return bind_definition(
        definition, target, args, env, device, author_program="chunk_gated_delta",
        extra_metadata={"author_options": options},
    )


def build(name):
    participants_by_name = {
        label: Implementation(label, partial(prepare, target, author))
        for target in TARGETS for label, author in zip(participants(target), AUTHORS, strict=True)
    }
    participants_by_name.update({
        label: Implementation(label, partial(prepare_application, target, narrow, beta_first))
        for target in APPLICATION_TARGETS
        for label, (_, narrow, beta_first) in zip(application_pair(target), APPLICATION_ARMS, strict=True)
    })
    cases = [Case(f"T{n}", {"length": n}) for n in LENGTHS.values()]
    return Workload(PATH, cases, inputs, participants_by_name, family="decomposition",
                    oracle=reference, fp64_oracle=partial(reference, high_precision=True),
                    tolerance=ToleranceOverride(atol=.1, rtol=.05, allow_same_fallback=False,
                                                reason="Fixed BF16 sequence and FP32 state bounds"))

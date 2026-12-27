"""Causal fold with fixed input coordinates, precision and launch boundary."""
from functools import partial

import numpy as np

from ..fixtures.segment_folds import SHAPES, inputs
from ..harness.numerics import ToleranceOverride
from ..model import Case, Implementation, Workload
from . import schedules
from .submitted import Operator, generated


BOUNDARIES = (65, 129, 257)
GROUPED_LENGTHS = {f"B2-HQ32-HK8-Q16-K{k}-D128-f16-noncausal": k
                   for k in (2048, 4096, 8192)}
GROUPED_CASE = "B2-HQ32-HK8-Q16-K4096-D128-f16-noncausal"


def register(suite):
    from .semantics import declare

    declare("owner-reuse/grouped", "float16", dtypes=())
    suite.register(name="owner-reuse/grouped", argument="grouped", family="owner-reuse",
                   implementations=("intent:mojo",), factory="intentbench.workloads.segment_folds:build",
                   oracle="intentbench.workloads.segment_folds:grouped_reference")
    declare("owner-reuse/panels", "float16", dtypes=())
    suite.register(name="owner-reuse/panels", argument="panels", family="owner-reuse",
                   implementations=("intent:mojo",), factory="intentbench.workloads.segment_folds:build",
                   oracle="intentbench.workloads.segment_folds:grouped_reference")

    for target in ("mojo", "rvv", "bangc", "triton", "cutile"):
        key = "segment-folds/" + target
        declare(key, "float16", dtypes=())
        suite.register(name=key, argument=target, family="segment-folds",
                       implementations=("intent:" + target,),
                       factory="intentbench.workloads.segment_folds:build",
                       oracle="intentbench.workloads.segment_folds:oracle")


def sample(target, case, seed):
    if "boundary" not in case.parameters:
        return inputs(target, case, seed)
    length = case.parameters["boundary"]
    shape = (1, 2, length, 64)
    query = np.zeros(shape, dtype=np.float16)
    keys = np.zeros_like(query)
    values = np.ones_like(query)
    # Nonfinite coordinates first participate in the second segment.
    # The first 64 rows must be independent of these values even when
    # the traversal physically visits the invisible suffix.
    values[:, :, 64, :3] = [np.nan, np.inf, -np.inf]
    return query, keys, values, .125


def oracle(case, data):
    if "boundary" in case.parameters:
        # With zero scores each prefix output is its arithmetic mean.
        # Compute the mean over visible members only, avoiding 0 * infinity.
        values = data[2].astype(np.float64)
        count = np.arange(1, values.shape[2] + 1, dtype=np.float64)
        return (np.cumsum(values, axis=2) / count[:, None]).astype(np.float16)
    arrays = tuple(a.detach().cpu().numpy() if hasattr(a, "detach") else a for a in data)
    out = schedules.oracle("online_attention", case, arrays)
    if isinstance(data[0], np.ndarray):
        return out
    import torch
    return torch.from_numpy(out)


def prepare(target, case, data, env):
    if target == "mojo" and "boundary" not in case.parameters:
        spec = Operator("online_attention", "float16", SHAPES[case.name], .02, .02)
        return generated(spec, target, case, data, env)
    return schedules.prepare("online_attention", target, case, data, env)


def grouped_inputs(case, seed):
    import torch

    rng = torch.Generator().manual_seed(seed)
    q = torch.randn(2,32,16,128, dtype=torch.float16, generator=rng)
    k, v = (torch.randn(2,8,GROUPED_LENGTHS[case.name],128, dtype=torch.float16, generator=rng)
            for _ in range(2))
    return q,k,v,128**-.5


def grouped_reference(case, data):
    from ..references.host_arithmetic import flash_attention_bf16_fwd
    return flash_attention_bf16_fwd(*data, causal=False)


def grouped_panels(case, data, env):
    from ..implementations.program import bind_definition
    from ..intent_examples import load_intent_examples
    from ..model import EnvironmentUnavailable
    if env.device != "cpu" or env.threads != 8:
        raise EnvironmentUnavailable("grouped panel attribution requires eight CPU cores")
    definition = load_intent_examples(env).grouped_attention
    return bind_definition(definition, "mojo", data, env, "cpu", author_program=definition.name)


def build(target):
    if target in ("grouped", "panels"):
        op = Operator("grouped_attention", "float16", (2,32,8,16,4096,128), .05, .02)
        prepare_call = grouped_panels if target == "panels" else partial(generated, op, "mojo")
        participant = Implementation("intent:mojo", prepare_call)
        cases = list(GROUPED_LENGTHS) if target == "panels" else [GROUPED_CASE]
        return Workload("owner-reuse/" + target, list(map(Case, cases)), grouped_inputs,
                        {participant.name: participant}, family="owner-reuse", oracle=grouped_reference,
                        tolerance=ToleranceOverride(atol=.05, rtol=.02, allow_same_fallback=False,
                                                    reason="Original noncausal grouped FP16 host comparison"))
    participant = "intent:" + target
    cases = [] if target in ("triton", "cutile") else [Case(key) for key in SHAPES]
    cases.extend(Case(f"prefix-{length}", {"boundary": length}) for length in BOUNDARIES)
    return Workload("segment-folds/" + target, cases, partial(sample, target),
                    {participant: Implementation(participant, partial(prepare, target))},
                    family="segment-folds", oracle=oracle,
                    tolerance=ToleranceOverride(atol=.02, rtol=.02, allow_same_fallback=False,
                                                reason="Original causal FP16 full output"))

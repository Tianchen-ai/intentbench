"""Segment boundaries, emitted prefixes and ordered scatter under collisions."""
from functools import partial

import numpy as np

from ..exits import intent_implementation_names, resolve_backend_device
from ..harness.numerics import ToleranceOverride
from ..implementations.program import bind_definition
from ..intent_examples import load_intent_examples
from ..model import Case, Implementation, Workload
from ..references.prefixes import evaluate
from ._domain_common import transfer_tensors


CONTROLS = {"linear_rescaling": "collision_mass", "restart_emission": "linear_scan",
            "reverse_operands": "backlog"}
TRANSITIONS = ("backlog", "bounded_queue", "parallel_queues", "segmented_moments")
TRANSITION_LENGTHS = (1, 7, 31, 32, 33, 65, 257, 1024, 1025, 4099)
LENGTHS = {
    "collision_mass": (63, 64, 65, 129),
    "linear_scan": (63, 64, 65, 129),
    "backlog": (7, 257, 4099),
    "bounded_queue": (7, 257, 4099),
    "parallel_queues": (7, 257, 4099),
    "radix_pass": (31, 32, 33, 257, 4093, 4096, 4097),
    "index_add": (31, 32, 33, 257, 4093, 4096, 4097),
}


def register(suite):
    from .semantics import declare
    for name in (*LENGTHS, *CONTROLS, "segmented_moments"):
        algorithm = CONTROLS.get(name, name)
        dtype = "float32" if algorithm in ("collision_mass", "linear_scan", "index_add") else "int32"
        declare("order/" + name, dtype, reduction="length", dtypes=())
        suite.register(name="order/" + name, family="order",
                       factory="intentbench.workloads.order:build", argument=name,
                       implementations=intent_implementation_names(),
                       oracle="intentbench.references.prefixes:evaluate")


def inputs(name, case, seed):
    rng = np.random.default_rng(seed)
    n = case.parameters["length"]
    if case.parameters.get("transitions"):
        import torch
        generator = torch.Generator().manual_seed(seed + n)
        events = torch.randint(-9, 10, (16, n), dtype=torch.int32, generator=generator)
        events[0].fill_(-4)
        events[1].fill_(7)
        events[2, ::2], events[2, 1::2] = -23, 11
        events[3, ::2], events[3, 1::2] = 11, -23
        initial = np.arange(16, dtype=np.int32) * 3
        if name == "segmented_moments":
            keep = torch.randint(0, 2, events.shape, dtype=torch.int32,
                                 generator=torch.Generator().manual_seed(735 + n))
            keep[0].fill_(1)
            keep[1].zero_()
            keep[2:5].fill_(1)
            keep[2, 0] = keep[3, -1] = 0
            for i in (30, 31, 32, 63, 64, 255, 256, 1023, 1024, 4095, 4096):
                if i < n:
                    keep[4, i] = 0
            return events.numpy(), keep.numpy()
        if name == "bounded_queue":
            return events.numpy(), initial, initial + (np.arange(16, dtype=np.int32) * 13) % 19
        return events.numpy(), initial
    if name == "collision_mass":
        scores = rng.uniform(-4., 4., (9, n)).astype("f")
        mask = (rng.random(scores.shape) > .25).astype(np.int32)
        # A later segment changes the maximum by a known amount.
        mask[0] = 1
        scores[0] = 0
        scores[0, 64:] = 2
        # One empty row, one empty first segment, one empty last segment.
        mask[1] = 0
        mask[2, :64] = 0
        mask[3, 64:] = 0
        mask[4, ::2] = 0
        scores[mask == 0] = np.nan
        scores[3, 64:] = np.inf
        return scores, mask
    if name == "linear_scan":
        # Dyadic entries keep every sum exactly representable in binary32.
        q, k, v = (rng.integers(-1, 2, size=(3, n, d)).astype("f") for d in (4, 4, 3))
        q[0] = 1
        k[0] = .25
        v[0] = 1.
        return q, k, v, np.full((3, 4, 3), 7., "f")
    if name in ("backlog", "bounded_queue", "parallel_queues"):
        levels = np.array([0, 1, 7, 2, 3, 0, 11, 15], np.int32)
        events = rng.integers(-7, 8, (8, n), dtype=np.int32)
        events[0, :2] = (-3, 2)
        if name == "bounded_queue":
            return events, levels, np.array([0, 1, 7, 8, 31, 4, 16, 17], np.int32)
        return events, levels
    if name == "radix_pass":
        keys = rng.integers(0, 1024, (3, n), dtype=np.int32)
        keys[0] = 11
        keys[1] = keys[1] % 16
        payload = np.arange(keys.size, dtype=np.int32).reshape(keys.shape)
        return keys, payload, 4, 32
    if name == "index_add":
        base = rng.integers(-4, 5, (37, 9)).astype("f")
        source = rng.integers(-2, 3, (n, 9)).astype("f")
        indices = rng.integers(0, 36, n, dtype=np.int32)
        indices[::2] = 0
        return base, indices, source
    raise KeyError(name)


def prepare(name, implementation, case, data, env):
    examples = load_intent_examples(env)
    if name in CONTROLS:
        from ..fixtures.invalid_summaries import programs
        definition = programs(examples)[name]
    else:
        definition = getattr(examples, name)
    device = resolve_backend_device(env, implementation)
    target = implementation.split(":")[1]
    args = transfer_tensors(data, device)
    config = None
    metadata = {"output_validation": "all", "negative_control": name in CONTROLS}
    if CONTROLS.get(name, name) in ("collision_mass", "linear_scan"):
        config = {"exits": {target: {"options": {"segment_width": 64}}}}
        metadata["requested_segment_width"] = 64
    return bind_definition(definition, target, args, env, device, configuration=config,
                           author_program=name, extra_metadata=metadata)


def oracle(name, case, data, *, high_precision=False):
    return evaluate(name, data, high_precision=high_precision)


def build(name):
    algorithm = CONTROLS.get(name, name)
    cases = [Case(f"T{n}", {"length": n}) for n in LENGTHS.get(algorithm, ())]
    if name in TRANSITIONS:
        cases.extend(Case(f"events{n}", {"length": n, "transitions": True})
                     for n in TRANSITION_LENGTHS)
    impls = {tag: Implementation(tag, partial(prepare, name, tag)) for tag in intent_implementation_names()}
    tol = ToleranceOverride(
        atol=3.e-5 if algorithm == "collision_mass" else 0.,
        rtol=2.e-5 if algorithm == "collision_mass" else 0.,
        allow_same_fallback=False,
        reason="Direct binary64 exponential sums, or exactly representable integer and dyadic prefixes.",
    )
    return Workload("order/" + name, cases, partial(inputs, algorithm), impls,
                    oracle=partial(oracle, algorithm), family="order", tolerance=tol,
                    fp64_oracle=partial(oracle, algorithm, high_precision=True))

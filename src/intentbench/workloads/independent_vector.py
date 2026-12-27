"""The six auxiliary CPU comparisons, separate from the GGML vector rows."""

from functools import partial
import random
import struct

import numpy as np

from ..harness.numerics import ToleranceOverride
from ..intent_examples import load_intent_examples
from ..model import Case, EnvironmentUnavailable, Implementation, Workload
from ..references.quantization import projection


AUTHORS = {
    "i8_gemv_bias": "int8_gemm",
    "i8_gemm_bias": "int8_gemm",
    "causal_attention_f32": "natural_attention_fold",
    "causal_linear_attention_f32": "linear_attention_scan",
    "q4_k_projection": "project_rows",
    "q4_k_projection_ime": "project_rows",
}
BASELINE = "independent-rvv"
LINEAR = "causal_linear_attention_f32"
RECURRENCE = "intent:rvv@ordered"
ATTENTION = "causal_attention_f32"
FACTORED = "intent:rvv@factored"
ALTERNATIVES = {
    LINEAR: (RECURRENCE, "causal_linear_attention"),
    ATTENTION: (FACTORED, "causal_attention_f32"),
}


def register(suite):
    from .semantics import declare

    for name in AUTHORS:
        path = "vector-source/" + name
        declare(path, "int8" if name.startswith("i8_") else "float32", dtypes=())
        suite.register(
            name=path,
            family="vector-source",
            argument=name,
            factory="intentbench.workloads.independent_vector:build",
            implementations=("intent:rvv", BASELINE) + (
                (ALTERNATIVES[name][0],) if name in ALTERNATIVES else ()
            ),
            default_baseline=BASELINE,
            oracle="intentbench.workloads.independent_vector:reference",
        )


def inputs(name, case, seed):
    if name.startswith("i8_"):
        # The Torch CPU generator draws one MT19937 word per element for
        # these power-of-two intervals. Draw int32 before narrowing.
        rng = np.random.RandomState(seed)
        rows = 1 if name == "i8_gemv_bias" else 128
        a = rng.randint(-128, 128, (rows, 4096), dtype=np.int32).astype(np.int8)
        b = rng.randint(-128, 128, (4096, 4096), dtype=np.int32).astype(np.int8)
        return a, b, rng.randint(-1024, 1024, (4096,), dtype=np.int32)
    rng = random.Random(seed)
    if name.startswith("q4_"):
        records = bytearray(rng.randbytes(4096 * 16 * 144))
        for i in range(0, len(records), 144):
            struct.pack_into("<ee", records, i, rng.uniform(0.001, 0.004), rng.uniform(0.002, 0.008))
        x = np.fromiter((rng.uniform(-1.0, 1.0) for _ in range(4096)), np.float32)
        # These fixed inputs have a unique extreme in every activation block.
        a = np.abs(x.reshape(16, 256))
        if not np.all((a == a.max(1, keepdims=True)).sum(1) == 1):
            raise ValueError("projection comparison requires unambiguous signed extrema")
        return np.frombuffer(records, np.uint8).reshape(4096, 16, 144), x.reshape(1, 16, 256)
    data = tuple(
        np.fromiter((rng.gauss(0.0, 1.0) for _ in range(8 * 128 * 32)), np.float32).reshape(8, 128, 32)
        for _ in range(3)
    )
    return data if name == "causal_linear_attention_f32" else (*data, 32**-0.5)


def reference(name, case, data, *, ideal=False):
    if name.startswith("i8_"):
        a, b, bias = data
        return (a.astype(np.float64) @ b.astype(np.float64) + bias).astype(np.int32)
    dtype = np.float64 if ideal else np.float32
    if name.startswith("q4_"):
        return projection(*data).astype(dtype)
    q, k, v = (x.astype(np.float64) for x in data[:3])
    kt = k.swapaxes(-1, -2)
    if len(data) == 3:
        return (np.tril(q @ kt) @ v).astype(dtype), (kt @ v).astype(dtype)
    score = (q @ kt) * data[3]
    score[:, np.triu(np.ones(score.shape[1:], bool), 1)] = -np.inf
    p = np.exp(score - score.max(-1, keepdims=True))
    return ((p / p.sum(-1, keepdims=True)) @ v).astype(dtype)


def generated(symbol, case, data, env):
    from ..implementations.program import bind_definition

    if env.device != "cpu" or env.threads != 1:
        raise EnvironmentUnavailable("the independent RVV study uses one CPU core")
    definition = getattr(load_intent_examples(env), symbol)
    return bind_definition(definition, "rvv", data, env, "cpu", author_program=symbol)


def build(name):
    from ..implementations.independent_vector import prepare
    from ..studies.archive import catalog

    (row,) = (r for r in catalog() if r.source == "cpu" and r.target == "rvv" and r.kernel == name)
    bounds = (
        (0.0, 0.0)
        if name.startswith("i8_")
        else ((0.0001, 0.002) if name.startswith("q4_") else (0.0002, 0.00001))
    )
    limit = ToleranceOverride(
        *bounds, allow_same_fallback=False, reason="Original independent RVV comparison"
    )
    impl = {
        "intent:rvv": Implementation("intent:rvv", partial(generated, AUTHORS[name])),
        BASELINE: Implementation(BASELINE, partial(prepare, name)),
    }
    if name in ALTERNATIVES:
        arm, other = ALTERNATIVES[name]
        impl[arm] = Implementation(arm, partial(generated, other))
    return Workload(
        "vector-source/" + name,
        [Case(row.case)],
        partial(inputs, name),
        impl,
        family="vector-source",
        default_baseline=BASELINE,
        oracle=partial(reference, name),
        fp64_oracle=partial(reference, name, ideal=True),
        tolerance=limit,
    )

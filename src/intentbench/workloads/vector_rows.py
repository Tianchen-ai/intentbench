"""Single-core vector row and packed projection comparisons against GGML."""

from functools import partial

import numpy as np

from ..harness.numerics import ToleranceOverride
from ..model import Case, EnvironmentUnavailable, Implementation, Workload
from ..references.quantization import projection, q4_values, q8_records
from ..intent_examples import load_intent_examples


# Operation, product definition, independent input rows, reduction width.
ROWS = {
    "softmax_row": (0, "shifted_exp_and_mass", 183, 4096),
    "rms_norm": (1, "rms_norm_unweighted", 183, 4096),
    "q8_k_quantize": (2, "encode_extrema", 128, 14336),
    "q4_k_dequantize": (3, "decode_rows", 1024, 4096),
    "q4_k_decode": (4, "project_rows", 1, 4096),
    "q4_k_prefill": (4, "project_rows", 128, 4096),
}


def register(suite):
    for name in ROWS:
        suite.register(
            name="rows/" + name, family="vector_rows", argument=name,
            factory="intentbench.workloads.vector_rows:build",
            implementations=("intent:rvv", "ggml"), default_baseline="ggml",
            oracle="intentbench.workloads.vector_rows:reference",
        )


def inputs(op, case, seed):
    p = case.parameters
    rows, k = p["rows"], p["k"]
    if min(rows, k, p.get("n", 1)) < 1 or op >= 2 and k % 256:
        raise ValueError("expected positive extents and whole K-quant records")
    varied = bool(p.get("varied"))
    rng = np.random.default_rng(seed + int(varied))
    if op <= 1:
        return (rng.uniform(-1., 1., (rows, k)).astype(np.float32),)
    if op == 2:
        x = ((np.arange(rows * k) % 31 - 15) / 16.).astype(np.float32).reshape(-1, 256)
        if varied:
            x[:] = rng.standard_normal(x.shape)
            x[0] = 0
            if len(x) > 1:
                x[1, :2] = [8, -8]
        return (x,)
    if op == 3:
        return ()
    x = ((np.arange(rows * k) * 37 % 251 - 125) / 17.).astype(np.float32).reshape(rows, -1, 256)
    if varied:
        x[:] = rng.uniform(-1., 1., x.shape)
    return (x,)


def encode(op, case, data, env):
    from ..implementations.ggml_rows import make_records

    p = case.parameters
    seeds = list(range(23)) if p.get("varied") else [-1 if op == 3 else 9]
    weights = make_records(env, p.get("n", p["rows"]), p["k"] // 256, seeds)
    return (weights, *data)


def reference(op, case, data, *, high_precision=False):
    # Arithmetic and output storage are separate obligations. The ordinary
    # comparison checks the actual ABI, while the second oracle retains FP64.
    result_type = np.float64 if high_precision else np.float32
    if op <= 1:
        x = data[0].astype(np.float64)
        if op == 0:
            values = np.exp(x - 1.25)
            return values.astype(result_type), values.sum(axis=1).astype(result_type)
        return (x / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1.e-5)).astype(result_type)
    if op == 2:
        return q8_records(data[0].astype(np.float32), tie_break="negative")
    if op == 3:
        return q4_values(data[0], result_type)
    return projection(*data).astype(result_type, copy=False)


def metadata(op, case):
    return {**({"signed_extremum_tie": "negative"} if op == 2 else {}),
            "latency_divisor": case.parameters["rows"] if op <= 1 else 1,
            "timing_boundary": ("row_exp_and_mass", "row_rms", "batch_quantization",
                                "batch_dequantization", "activation_quantization_and_projection")[op]}


def prepare(op, symbol, case, data, env):
    from ..implementations.program import bind_definition

    if env.device != "cpu" or env.threads != 1:
        raise EnvironmentUnavailable("the GGML vector row comparison requires one RISC-V worker")
    args = data
    if op == 0:
        args = (*data, 1.25)
    elif op == 1:
        args = (*data, 1.0 / case.parameters["k"], 1.e-5)
    return bind_definition(getattr(load_intent_examples(env), symbol), "rvv", args, env, "cpu",
                           author_program=symbol, extra_metadata=metadata(op, case))


def build(name):
    from ..implementations.ggml_rows import prepare as ggml

    op, symbol, rows, k = ROWS[name]
    p = {"rows": rows, "k": k}
    if op == 4:
        p["n"] = 4096
    atol, rtol = ((2.e-5, 3.e-5), (1.e-5, 1.e-5), (0., 0.), (0., 0.), (.003, .0001))[op]
    return Workload(
        "rows/" + name, [Case("single_core", p)], partial(inputs, op),
        {"intent:rvv": Implementation("intent:rvv", partial(prepare, op, symbol)),
         "ggml": Implementation("ggml", partial(ggml, op))},
        family="vector_rows", default_baseline="ggml", oracle=partial(reference, op),
        fp64_oracle=partial(reference, op, high_precision=True),
        prepare_inputs=partial(encode, op) if op >= 3 else None,
        parameter_keys=(*p, "varied"),
        tolerance=ToleranceOverride(atol=atol, rtol=rtol, allow_same_fallback=False,
            reason="GGML row protocol with exact record encoding and independent projection arithmetic"),
    )

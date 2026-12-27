from functools import partial
import numpy as np

from intentbench.harness import transfer_to_device

from ..exits import resolve_backend_device, intent_exit_names, intent_implementation_names
from ..model import Case, Implementation, Workload
from ..providers import provider_implementations

SYMBOLS = {
    "gemm": "linear",
    "q4_projection": "project_rows",
    "rms_norm": "rms_norm_unweighted",
    "q4_dot": "q4_dot",
    "q8_quantize": "encode_blocks",
}
NAMES = tuple(SYMBOLS)
V2_SYMBOLS = SYMBOLS


def q8_reference(case, inputs):
    from ..references.quantization import q8_records

    return q8_records(inputs[1]).ravel()


def q4_projection_fp64_reference(case, inputs):
    from .quantization_refs import q4_projection_reference

    weights, activation = inputs
    groups = weights.shape[1]
    act = np.asarray(activation)
    if act.ndim == 2 and act.shape == (groups, 256):
        act_3d = act[None, :, :]
    elif act.ndim == 2 and act.shape[1] == groups * 256:
        act_3d = act.reshape(act.shape[0], groups, 256)
    elif act.ndim == 3 and act.shape[1:] == (groups, 256):
        act_3d = act
    else:
        raise ValueError("FP32 activation must match the packed Q4_K reduction extent")
    return np.stack([q4_projection_reference(weights, row, fp64=True) for row in act_3d], axis=0)


def q4_dot_fp64_reference(case, inputs):
    from .quantization_refs import q4_q8_dot

    weights, activation = inputs
    records = activation.reshape(-1, 292)
    scale = records[:, :4].copy().view("<f4").reshape(-1)
    codes = records[:, 4:260].view(np.int8)
    return q4_q8_dot(weights, scale, codes, fp64=True)[None, :]


def _resolve_rvv_intent_definition(symbol: str, env):
    from ..intent_examples import load_intent_examples

    examples = load_intent_examples(env)
    return getattr(examples, symbol)


def register(suite):
    intent_impls = intent_implementation_names()
    for name in NAMES:
        wname = "rvv/" + name
        suite.register(
            name=wname,
            family="rvv",
            factory="intentbench.workloads.rvv:build",
            argument=name,
            tags=(wname,),
            implementations=intent_impls,
            default_baseline="ggml",
            oracle=(
                "intentbench.workloads.rvv:q8_reference"
                if name == "q8_quantize"
                else f"intentbench.workloads.rvv:build({name}).oracle"
            ),
        )


def build(name):
    if name not in NAMES:
        raise KeyError(name)
    wname = "rvv/" + name
    cases = [Case("decode", {"m": 1, "n": 128, "k": 1024}), Case("prefill", {"m": 128, "n": 128, "k": 1024})]
    if name == "rms_norm":
        cases = [Case("rows", {"m": 32, "n": 1024, "k": 1024})]
    if name in {"q4_dot", "q8_quantize"}:
        cases = [Case("vector", {"m": 1, "n": 1, "k": 4096})]

    def inputs(case, seed):
        rng = np.random.default_rng(seed)
        p = case.parameters
        from ._variant_inputs import cast_primary
        data = (
            rng.normal(size=(p["n"], p["k"])).astype("float32"),
            rng.normal(size=(p["m"], p["k"])).astype("float32"),
        )
        return cast_primary(data, "float32", p.get("dtype", "float32"))

    def prepare_oracle(case, data, env):
        from ..implementations.native_libraries import ggml

        if name == "q4_projection":
            weights, activation = data
            act = np.asarray(activation, dtype=np.float32)
            groups = weights.shape[1]
            if act.ndim == 3 and act.shape[1:] == (groups, 256):
                act = np.ascontiguousarray(act.reshape(act.shape[0], groups * 256))
            elif act.ndim == 2 and act.shape == (groups, 256) and case.parameters.get("m") == 1:
                act = np.ascontiguousarray(act.reshape(1, groups * 256))
            data = (weights, act)
        operation = name + "_packed" if name in {"q4_dot", "q4_projection"} else name
        return ggml(operation, case, data, env, reference=True)

    if name == "q8_quantize":
        oracle = q8_reference
    elif name == "rms_norm":
        def oracle(case, x):
            value = x[1]
            acc = value.astype(np.float32)
            return (acc / np.sqrt((acc ** 2).mean(-1, keepdims=True) + 1e-5)).astype(value.dtype)
    elif name == "gemm":
        def oracle(case, x):
            weights, activations = x
            acc = np.result_type(np.float32, activations.dtype) if activations.dtype.name != "bfloat16" else np.float32
            return (activations.astype(acc) @ weights.astype(acc).T).astype(activations.dtype)
    else:
        oracle = Implementation("dequantized_scalar_oracle", prepare_oracle)

    def encode(case, data, env):
        from ..implementations.native_libraries import pack_q4

        return pack_q4(data, env, packed_activation=name == "q4_dot")

    def prepare_intent(backend, case, data, env):
        from ..implementations.program import bind_definition

        device = resolve_backend_device(env, backend, is_intent_exit=True)
        symbol = SYMBOLS[name]
        defn = _resolve_rvv_intent_definition(symbol, env)
        if name == "gemm":
            weights, activations = data
            args = (activations, weights)
        elif name == "rms_norm":
            args = (data[1], 1.0 / data[1].shape[-1], 1e-5)
        elif name == "q8_quantize":
            args = (data[1].reshape(-1, 256),)
        elif name == "q4_projection":
            weights, activation = data
            args = (weights, activation.reshape(activation.shape[0], -1, 256))
        else:
            weights, activation = data
            args = (weights, activation.reshape(-1, 292))
        if device != "cpu":
            from ._domain_common import to_torch_data

            args = tuple(transfer_to_device(x, device) if hasattr(x, "to") else x
                         for x in to_torch_data(args))
        call = bind_definition(defn, backend, args, env, device, author_program=symbol)
        if name == "q8_quantize":
            raw_res = call.result
            call.result = lambda: raw_res().reshape(-1)
        elif name == "q4_dot":
            raw_res = call.result
            call.result = lambda: raw_res().reshape(1, -1)
        return call

    impls = provider_implementations(wname)
    for backend in intent_exit_names():
        key = "intent:" + backend
        impls[key] = Implementation(key, partial(prepare_intent, backend))
    return Workload(
        wname,
        cases,
        inputs,
        impls,
        oracle=oracle,
        fp64_oracle={"q4_projection": q4_projection_fp64_reference,
                     "q4_dot": q4_dot_fp64_reference}.get(name),
        family="rvv/" + name,
        default_baseline="ggml",
        prepare_inputs=encode if name in {"q4_dot", "q4_projection"} else None,
    )

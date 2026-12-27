"""Eight-core prepared comparisons with the original Mojo and MAX sources."""
from functools import partial
from importlib import import_module
from pathlib import PurePosixPath
from types import SimpleNamespace

from ..harness import sample_timer
from ..harness.numerics import ToleranceOverride
from ..implementations.program import bind_definition
from ..intent_examples import load_intent_examples
from ..model import Case, EnvironmentUnavailable, Implementation, PreparedCall, Workload
from ..studies.archive import catalog


# The comparison entry, unlike the high-level math oracle, is a timed native
# implementation. Keep the two distinct even when the original names coincide.
OPERATORS = {
    "causal_attention_f32": ("natural_attention_fold", (8, 128, 32), 2e-4, 1e-5),
    "causal_linear_attention_f32": ("linear_attention_scan", (8, 128, 32), 2e-4, 1e-5),
    "batched_row_affine": ("batched_row_affine", (17, 257, 4093), 2e-6, 0.),
    "weighted_rms_norm": ("rms_norm", (8192, 4096), 5e-5, 0.),
    "weighted_layer_norm": ("layer_norm", (8192, 4096), 5e-5, 1e-5),
    "dense_gemm_f32": ("gemm", (1024, 1024), 2e-4, 1e-5),
    "stable_softmax": ("softmax_reciprocal", (8192, 8192), 1e-6, 1e-5),
}

REFERENCES = {"Authored Mojo": "mojo", "Modular/MAX": "max"}


def register(suite):
    from .semantics import declare
    for name in OPERATORS:
        path = "native/" + name
        reference = REFERENCES[source(name).reference]
        declare(path, "float32", dtypes=())
        suite.register(name=path, family="native", argument=name,
                       factory="intentbench.workloads.native_cpu:build",
                       implementations=("intent:mojo", reference), default_baseline=reference,
                       oracle="intentbench.workloads.native_cpu:oracle")


def source(name):
    record, = (r for r in catalog() if r.source == "cpu" and r.kernel == name
               and r.target == "mojo" and r.scope == "operator")
    return record


def inputs(name, case, seed):
    import torch
    rng = torch.Generator().manual_seed(seed)
    def sample(shape):
        return torch.randn(shape, dtype=torch.float32, generator=rng)
    shape = OPERATORS[name][1]
    x = sample(shape)
    if name == "batched_row_affine":
        return x, sample(shape[:-1]), sample(shape[:-1])
    if name == "dense_gemm_f32":
        return x, sample(shape)
    if name == "stable_softmax":
        return (x,)
    if name in ("weighted_rms_norm", "weighted_layer_norm"):
        affine = (sample(shape[-1:]),) if name == "weighted_layer_norm" else ()
        return x, sample(shape[-1:]), *affine, 1. / shape[-1], 1e-6
    if name in ("causal_attention_f32", "causal_linear_attention_f32"):
        args = (x, sample(shape), sample(shape))
        return (*args, shape[-1] ** -.5) if name == "causal_attention_f32" else args
    raise KeyError(name)


def oracle(name, case, data):
    """Evaluate the unfactored math and all visible state in FP64."""
    import torch
    x, *other = (t.double() if isinstance(t, torch.Tensor) else t for t in data)
    if name == "causal_attention_f32":
        k, v, scale = other
        score = (x @ k.transpose(-1, -2)) * scale
        causal = torch.ones(score.shape[-2:], dtype=torch.bool).tril()
        return (score.masked_fill(~causal, -torch.inf).softmax(-1) @ v).float()
    if name == "causal_linear_attention_f32":
        k, v = other
        # Prefix algebra is independent of the compiler's segment width.
        return ((x @ k.transpose(-1, -2)).tril() @ v).float(), (k.transpose(-1, -2) @ v).float()
    if name == "batched_row_affine":
        scale, bias = other
        return (x * scale[..., None] + bias[..., None]).float()
    if name == "weighted_rms_norm":
        weight, _, eps = other
        return (x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * weight).float()
    if name == "weighted_layer_norm":
        weight, bias, _, eps = other
        return torch.nn.functional.layer_norm(x, x.shape[-1:], weight, bias, eps).float()
    if name == "dense_gemm_f32":
        return (x @ other[0]).float()
    if name == "stable_softmax":
        return x.softmax(-1).float()
    raise KeyError(name)


def prepare(record, baseline, case, data, env):
    if env.threads != 8 or env.device not in ("auto", "cpu"):
        raise EnvironmentUnavailable("this native comparison uses eight cores on one CPU node")
    if not baseline:
        symbol = OPERATORS[record.kernel][0]
        program = getattr(load_intent_examples(env), symbol)
        return bind_definition(program, "mojo", data, env, "cpu", author_program=symbol)
    adapter = PurePosixPath(record.adapter).relative_to("cpu/baselines/mojo").with_suffix("")
    module = import_module("intentbench.references.modular_mojo." + ".".join(adapter.parts))
    native = module.prepare(SimpleNamespace(workers=8, executable=env.options.get("mojo")), *data)
    metadata = dict(library=record.reference,
                    reference_source=f"references/modular_mojo/{adapter}.py")
    return PreparedCall(native.launch, native.result, device="cpu", timing="cpu_native_monotonic",
                        owners=native, metadata=metadata,
                        native_measure=lambda settings: sample_timer(native, settings, metadata=metadata))


def build(name):
    record = source(name)
    reference = REFERENCES[record.reference]
    _, _, atol, rtol = OPERATORS[name]
    arms = {key: Implementation(key, partial(prepare, record, key == reference))
            for key in ("intent:mojo", reference)}
    return Workload("native/" + name, [Case(record.case)], partial(inputs, name),
                    arms, family="native", default_baseline=reference, oracle=partial(oracle, name),
                    tolerance=ToleranceOverride(atol=atol, rtol=rtol, allow_same_fallback=False,
                                                reason="Original FP32 native CPU workload bound"))

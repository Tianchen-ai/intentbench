"""One causal filter update, including the state mutation on both paths."""
from functools import partial
from pathlib import Path

from ..model import Case, Implementation, Workload
from .host import limits
from .submitted import Operator, coordinates, eager_launch, generated


STUDIES = {
    ("mojo", "causal_conv_update"): (64, "float16", "float16", .1, (.002, 0.)),
    ("mojo", "causal_conv_update_bf16"): (32, "bfloat16", "float32", 1., (.05, .05)),
    ("triton", "causal_conv1d_update"): (32, "bfloat16", "float32", 1., (.05, .05)),
}


def path(source, name):
    return f"convolution/{source}/{name}"


def register(suite):
    from .semantics import declare

    for (source, name), (_, dtype, *_) in STUDIES.items():
        key = path(source, name)
        declare(key, dtype, dtypes=())
        refs = ("intent:mojo", "torch") if source == "mojo" else ("intent:triton", "intent:cutile", "triton")
        suite.register(name=key, argument=f"{source}/{name}", family="convolution",
                       implementations=refs, default_baseline=refs[-1],
                       factory="intentbench.workloads.convolution_update:build",
                       oracle="intentbench.workloads.convolution_update:reference")


def inputs(source, name, case, seed):
    import torch

    torch.manual_seed(seed)
    rows, dtype, params, scale, _ = STUDIES[source, name]
    device = "cpu" if source == "mojo" else "cuda"

    def sample(shape, ty):
        value = torch.randn(shape, device=device, dtype=getattr(torch, ty))
        return value if scale == 1. else value * scale

    return (sample((rows, 4096), dtype), sample((rows, 4096, 4), dtype),
            sample((4096, 4), params), sample((4096,), params))


def reference(case, data, *, ideal=False):
    import torch

    x, initial, weight, bias = data
    updated = torch.cat((initial[..., 1:], x[..., None]), -1)
    dtype = torch.float64 if ideal else torch.float32
    dot = torch.einsum("bcw,cw->bc", updated.to(dtype), weight.to(dtype))
    output = torch.nn.functional.silu(dot + bias.to(dtype))
    return updated, output if ideal else output.to(x.dtype)


def prepare(source, name, spec, label, case, data, env):
    x, initial, weight, bias = data
    state = initial.clone()
    args = (x, state, weight, bias)
    if label == "torch":
        from ..references import pytorch_cpu
        call = eager_launch(pytorch_cpu.causal_conv_update, args)
        call.metadata.update(library="PyTorch CPU", reference_source="references/pytorch_cpu.py",
                             reference_function="causal_conv_update")
    elif label == "triton":
        from ..references.cuda_corpus import adapter
        from ..source_support import functional_launch, initial_launch, runtime_module

        location = adapter(source, name)
        runtime = runtime_module(None, location, "source_filter_update")
        module = runtime.RUNTIME.load_causal_conv(Path(runtime.__file__).with_name("ops.py"))

        def run():
            y, updated = module.causal_conv1d_update(x, state, weight=weight, bias=bias, activation="silu")
            return updated, y

        initial_launch(run, side="source")
        state.copy_(initial)
        call = functional_launch(run)
        call.device = env.device
        call.metadata.update(library="triton", reference_source=location,
                             reference_function="causal_conv1d_update")
    else:
        call = generated(spec, label.split(":")[1], case, args, env)
    # Prepared device calls already restore InOut buffers and their sentinels.
    if call.reset is None:
        call.reset = lambda: state.copy_(initial)
    call.replayable = False
    return call


def build(key):
    source, name = key.split("/")
    _, dtype, _, _, bounds = STUDIES[source, name]
    case, targets = coordinates(source, name)
    spec = Operator("causal_convolution_update", dtype, (), 0.)
    baseline = "torch" if source == "mojo" else "triton"
    labels = ["intent:" + target for target in targets] + [baseline]
    arms = {label: Implementation(label, partial(prepare, source, name, spec, label)) for label in labels}
    return Workload(path(source, name), [Case(case)], partial(inputs, source, name), arms,
                    family="convolution", default_baseline=baseline, oracle=reference,
                    fp64_oracle=partial(reference, ideal=True), tolerance=limits(((0., 0.), bounds)))

"""Complete data and affine gradients for the submitted normalization studies."""

from dataclasses import replace
from functools import partial

from ..model import Case, Implementation, Workload
from .host import limits
from .submitted import Operator, coordinates, eager_launch, generated


# The CPU and GPU studies use different distributions of saved statistics.
STUDIES = {
    ("mojo", "layer_norm_backward"): ("layer_norm_backward", "bfloat16",
                                      ((.05, 0.), (.125, 0.), (.125, 0.))),
    ("mojo", "group_norm_backward"): ("group_norm_backward", "float16",
                                      ((.02, 0.), (.25, 0.), (.25, 0.))),
    ("triton", "flaggems_group_norm_backward"): ("group_norm_backward", "float16",
                                                  ((.05, .02),) * 3),
}


def path(source, name):
    return f"gradients/{source}/{name}"


GROUP_PAIR = "decomposition/triton/flaggems_group_norm_backward"
GROUP_AUTHORS = ("group_norm_backward", "group_norm_backward_partials")


def gradient_authors(target):
    return tuple(f"intent:{target}@{symbol}" for symbol in GROUP_AUTHORS) + (
        f"intent:{target}@shared-inner-reductions",
    )


def register(suite):
    from .semantics import declare

    for (source, name), (_, dtype, _) in STUDIES.items():
        key = path(source, name)
        declare(key, dtype, dtypes=())
        refs = ("intent:mojo", "torch") if source == "mojo" else ("intent:triton", "intent:cutile", "triton")
        suite.register(name=key, argument=f"{source}/{name}", family="gradients",
                       implementations=refs, default_baseline=refs[-1],
                       factory="intentbench.workloads.normalization_backward:build",
                       oracle="intentbench.workloads.normalization_backward:reference")
    declare(GROUP_PAIR, "float16", dtypes=())
    suite.register(name=GROUP_PAIR, argument="triton/flaggems_group_norm_backward",
                   family="decomposition", default_baseline="triton",
                   implementations=tuple(a for t in ("triton", "cutile")
                                         for a in gradient_authors(t)) + ("triton",),
                   factory="intentbench.workloads.normalization_backward:gradient_pair",
                   oracle="intentbench.workloads.normalization_backward:reference")


def inputs(source, operation, case, seed):
    import torch

    torch.manual_seed(seed)
    if operation == "layer_norm_backward":
        x = torch.randn((4096, 4096), dtype=torch.bfloat16) * .5
        dy = torch.randn_like(x) * .05
        gain = torch.randn(4096, dtype=x.dtype)
        mean = x.float().mean(1)
        inv = torch.rsqrt((x.float() - mean[:, None]).square().mean(1) + 1.e-5)
        return x, dy, gain, mean, inv
    device = "cpu" if source == "mojo" else "cuda"
    x = torch.randn((32, 256, 1024), device=device, dtype=torch.float16)
    dy = torch.randn_like(x)
    gain = torch.randn(256, device=device, dtype=x.dtype)
    if source == "triton":
        mean = torch.randn((32, 32), device=device, dtype=x.dtype)
        inv = torch.rand_like(mean) + .5
        return x, dy, gain, mean, inv
    x, dy = x * .5, dy * .05
    grouped = x.float().view(32, 32, 8, 1024)
    mean = grouped.mean((2, 3)).half()
    centered = grouped - mean.float()[..., None, None]
    inv = torch.rsqrt(centered.square().mean((2, 3)) + 1.e-5).half()
    return x, dy, gain, mean, inv


def reference(case, data, *, ideal=False):
    """Apply the projection for each normalized sample using the saved statistics."""
    import torch

    x, dy, gain, mean, inv = data
    dtype = torch.float64 if ideal else torch.float32
    rows = mean.numel()
    z = (x.to(dtype).reshape(rows, -1) - mean.to(dtype).reshape(-1, 1)) * inv.to(dtype).reshape(-1, 1)
    grad = dy.to(dtype)
    adjoint = (grad * gain.to(dtype).view(1, -1, *([1] * (x.ndim - 2)))).reshape_as(z)
    scale = torch.einsum("ri,ri->r", adjoint, z) / z.shape[1]
    centered = adjoint - adjoint.mean(dim=1, keepdim=True) - scale[:, None] * z
    dx = (inv.to(dtype).reshape(-1, 1) * centered).view_as(x)
    dims = (0,) if x.ndim == 2 else (0, 2)
    weight = (grad * z.view_as(x)).sum(dims)
    bias = grad.sum(dims)
    if ideal:
        return dx, weight, bias
    affine_type = torch.float32 if x.ndim == 2 else gain.dtype
    return dx.to(x.dtype), weight.to(affine_type), bias.to(affine_type)


def prepare(source, name, spec, participant, case, data, env, *, fusion=None):
    if participant == "torch":
        from ..references import pytorch_cpu

        call = eager_launch(getattr(pytorch_cpu, spec.symbol), data)
        call.metadata.update(library="PyTorch CPU", reference_source="references/pytorch_cpu.py",
                             reference_function=spec.symbol)
        return call
    if participant == "triton":
        from ..references.cuda_corpus import prepare as upstream

        return upstream(source, name, data, env)
    if fusion is not None:
        # Only the third arm enables cross-call sharing. Its author is
        # identical to the first, including the reduction order.
        compiler = {**env.options.get("compiler", {}), "program_fusion": fusion}
        env = replace(env, options={**env.options, "compiler": compiler})
    size = data[0].numel() // data[3].numel()
    return generated(spec, participant.split(":")[1], case, (*data, 1. / size), env)


def build(key):
    source, name = key.split("/")
    symbol, dtype, tolerances = STUDIES[source, name]
    case, targets = coordinates(source, name)
    baseline = "torch" if source == "mojo" else "triton"
    spec = Operator(symbol, dtype, (), 0.)
    participants = ["intent:" + target for target in targets] + [baseline]
    arms = {label: Implementation(label, partial(prepare, source, name, spec, label))
            for label in participants}
    return Workload(path(source, name), [Case(case)], partial(inputs, source, symbol), arms,
                    family="gradients", default_baseline=baseline, oracle=reference,
                    fp64_oracle=partial(reference, ideal=True), tolerance=limits(tolerances))


def gradient_pair(key):
    """Change the author or compiler independently on identical saved statistics."""
    base = build(key)
    source, name = key.split("/")
    _, targets = coordinates(source, name)
    arms = {"triton": base.implementations["triton"]}
    for target in targets:
        plain, partials, shared = gradient_authors(target)
        for label, author in zip((plain, partials), GROUP_AUTHORS, strict=True):
            spec = Operator("group_norm_backward", "float16", (), 0., author=author)
            launch = partial(prepare, source, name, spec, f"intent:{target}", fusion=False)
            arms[label] = Implementation(label, launch)
        spec = Operator("group_norm_backward", "float16", (), 0., author=GROUP_AUTHORS[0])
        launch = partial(prepare, source, name, spec, f"intent:{target}", fusion=True)
        arms[shared] = Implementation(shared, launch)
    return replace(base, name=GROUP_PAIR, family="decomposition", implementations=arms)

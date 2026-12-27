"""Training loss, prediction, and in-place gradient comparisons."""
from functools import partial

from ..model import Case, Implementation, Workload
from ..studies.archive import catalog
from .host import limits
from .submitted import Operator, eager_launch, generated


GRAD_BF16 = ("classification_gradient", 8192, 32768, ((.05, .05), (.05, .01), (0., 0.)))
REGULARIZED = ("regularized_cross_entropy", 8192, 32768, ((.05, .01), (.05, .01)))
TASKS = {
    ("mojo", "fused_cross_entropy"): ("classification_gradient_f32", 4096, 16384,
                                       ((2e-5, 0.), (2e-4, 0.), (0., 0.))),
    ("mojo", "fused_cross_entropy_bf16"): GRAD_BF16,
    ("mojo", "flash_cross_entropy_bf16"): REGULARIZED,
    ("triton", "cross_entropy"): GRAD_BF16,
    ("triton", "flash_cross_entropy"): REGULARIZED,
}


def path(source, name):
    return f"classification/{source}/{name}"


def register(suite):
    from .semantics import declare
    for (source, name), (author, *_rest) in TASKS.items():
        key = path(source, name)
        declare(key, "float32" if author.endswith("_f32") else "bfloat16", dtypes=())
        refs = ("intent:mojo", "torch") if source == "mojo" else ("intent:triton", "intent:cutile", "triton")
        suite.register(name=key, argument=f"{source}/{name}", family="classification",
                       implementations=refs, default_baseline=refs[-1],
                       factory="intentbench.workloads.classification:build",
                       oracle="intentbench.workloads.classification:reference")


def inputs(author, device, case, seed):
    import torch
    torch.manual_seed(seed)
    m, n = case.parameters["tokens"], case.parameters["vocabulary"]
    full = author.endswith("_f32")
    x = torch.randn((m, n), dtype=torch.float32 if full else torch.bfloat16, device=device)
    if full:
        x.mul_(.5)
    labels = torch.randint(n, size=(m,), device=device, dtype=torch.int32 if full else torch.int64)
    if author != "regularized_cross_entropy":
        labels[::17] = -100
    return x, labels


def reference(author, case, data):
    import torch
    x, labels = data
    gradient = author != "regularized_cross_entropy"
    primary = torch.empty_like(labels, dtype=torch.float32)
    extra = torch.empty_like(labels) if gradient else torch.empty_like(primary)
    if gradient:
        dx = torch.empty_like(x)
    for start in range(0, len(x), 256):
        part = slice(start, start + 256)
        a = x[part].double()
        y = labels[part].long()
        valid = y != -100
        target = torch.where(valid, y, 0)[:, None]
        logz = a.logsumexp(-1)
        loss = logz - a.gather(-1, target).flatten()
        if gradient:
            # argmax returns the first maximum, including ties across tiles.
            extra[part] = torch.where(valid, a.argmax(-1), -1)
            grad = a.softmax(-1)
            grad.scatter_add_(1, target, -torch.ones_like(target, dtype=grad.dtype))
            dx[part] = torch.where(valid[:, None], grad, 0.)
        else:
            z = 1.e-4 * logz.square()
            extra[part] = torch.where(valid, z, 0.)
            loss = loss + z
        primary[part] = torch.where(valid, loss, 0.)
    return (dx, primary, extra) if gradient else (primary, extra)


def prepare(source, name, author, participant, case, data, env):
    mutable = author != "regularized_cross_entropy"
    x, y = data
    original = x.clone() if mutable and (source == "mojo" or participant == "triton") else None
    if participant.startswith("intent:"):
        spec = Operator(author, str(x.dtype).split(".")[-1], tuple(x.shape), 0.)
        call = generated(spec, participant.partition(":")[2], case, data, env)
    elif source == "mojo":
        from ..references import pytorch_cpu
        call = eager_launch(getattr(pytorch_cpu, name), data)
        call.metadata.update(library="PyTorch CPU", reference_function=name)
    else:
        from ..references.cuda_corpus import adapter
        from ..source_support import functional_launch, runtime_module
        location = adapter(source, name)
        runtime = runtime_module(None, location, "reference_triton_" + name)
        call = functional_launch(lambda: runtime.upstream((x, y)))
        if mutable:
            raw = call.result
            def ordered_results():
                loss, prediction, gradient = raw()
                return gradient, loss, prediction
            call.result = ordered_results
        call.device = env.device
        call.metadata.update(library="triton", reference_source=location)
    # Prepared Intent calls own their input-restore operation. Eager calls
    # and the reference kernel restore logits before the measured interval.
    if mutable and call.reset is None:
        if original is None:
            raise ValueError("the compiled in-place loss is missing its input restore")
        call.reset = lambda: x.copy_(original)
    return call


def build(key):
    source, name = key.split("/")
    author, m, n, tolerances = TASKS[source, name]
    shape, = {r.case for r in catalog() if r.corpus == source and r.kernel == name}
    if not shape.startswith(f"{m}x{n}-"):
        raise ValueError("the input extent must match the original loss")
    cpu = source == "mojo"
    names = ("intent:mojo", "torch") if cpu else ("intent:triton", "intent:cutile", "triton")
    arms = {label: Implementation(label, partial(prepare, source, name, author, label))
            for label in names}
    return Workload(path(source, name), [Case(shape, dict(tokens=m, vocabulary=n))],
                    partial(inputs, author, "cpu" if cpu else "cuda"), arms, family="classification",
                    default_baseline=names[-1], oracle=partial(reference, author),
                    tolerance=limits(tolerances))

"""Count, prefix, scatter and label with caller-owned counter initialization."""

from functools import partial

from ..model import Case, Implementation, Workload
from .host import limits
from .submitted import Operator, coordinates, generated, eager_launch


EXPERTS, BLOCK = 64, 128
NAME = "moe_alignment"


def register(suite):
    from .semantics import declare

    for source in ("cutile", "mojo"):
        key = "routes/" + source
        declare(key, "int32", dtypes=())
        _, targets = coordinates(source, NAME)
        baseline = "torch" if source == "mojo" else source
        suite.register(name=key, family="routes", argument=source,
                       factory="intentbench.workloads.routes:build",
                       implementations=tuple("intent:" + t for t in targets) + (baseline,),
                       default_baseline=baseline, oracle="intentbench.workloads.routes:reference")


def inputs(source, case, seed):
    import torch
    device = "cpu" if source == "mojo" else "cuda"
    return (torch.arange(8192, dtype=torch.int32, device=device).remainder(EXPERTS).reshape(-1, 2),)


def reference(case, data):
    import torch
    ids = data[0].flatten()
    slots, labels = [], []
    for expert in range(EXPERTS):
        hits = (ids == expert).nonzero().flatten().int()
        padded = (-len(hits)) % BLOCK
        slots.extend((hits, ids.new_full((padded,), len(ids))))
        labels.extend([expert] * ((len(hits) + padded) // BLOCK))
    routes = torch.cat(slots)
    return routes, ids.new_tensor(labels), ids.new_tensor([len(routes)])


def canonicalize(result):
    import torch
    # Only ticket order within contiguous blocks of one expert is immaterial.
    ids, labels, total = (torch.as_tensor(x).cpu() for x in result)
    size = int(total.item())
    if size < 0 or size % BLOCK or size > len(ids) or size // BLOCK > len(labels):
        raise ValueError("invalid padded alignment length")
    active = labels[:size // BLOCK]
    routes = ids[:size].clone()
    begin = 0
    for n in active.unique_consecutive(return_counts=True)[1].tolist():
        end = begin + n * BLOCK
        routes[begin:end] = routes[begin:end].sort().values
        begin = end
    return routes, active, total


def prepare(label, case, data, env):
    from ..references import pytorch_cpu
    ids, = data
    if label == "torch":
        call = eager_launch(pytorch_cpu.moe_align_block_size, (ids, BLOCK, EXPERTS))
        call.metadata.update(library="PyTorch CPU", reference_source="references/pytorch_cpu.py",
                             reference_function="moe_align_block_size")
        return call
    if label == "cutile":
        from ..source_support import functional_launch, runtime_module
        path = "references/tilegym/moe/fused/moe_runtime.py"
        runtime = runtime_module(None, path, "cutile_moe_runtime")
        call = functional_launch(lambda: runtime.align.moe_align_block_size(ids, BLOCK, EXPERTS))
        raw = call.result
        call.result = lambda: raw()[:3]
        call.device = env.device
        call.metadata.update(library="cutile", reference_source=path, reference_function="moe_align_block_size")
        return call

    capacity = ids.numel() + EXPERTS * (BLOCK-1)
    counts, cursors = ids.new_zeros(EXPERTS), ids.new_zeros(EXPERTS)
    routes = ids.new_full((capacity,), ids.numel())
    labels = ids.new_full(((capacity+BLOCK-1)//BLOCK,), -1)
    args = ids, counts, cursors, routes, labels
    spec = Operator("align_with_scratch", "int32", (), 0.)
    call = generated(spec, label.split(":")[1], case, args, env)
    original_reset = call.reset
    def reset():
        if original_reset:
            original_reset()
        counts.zero_()
        cursors.zero_()
        routes.fill_(ids.numel())
        labels.fill_(-1)
    call.reset = reset
    call.replayable = False
    return call


def build(source):
    case, targets = coordinates(source, NAME)
    baseline = "torch" if source == "mojo" else source
    arms = ["intent:" + t for t in targets] + [baseline]
    return Workload("routes/" + source, [Case(case)], partial(inputs, source),
                    {k: Implementation(k, partial(prepare, k)) for k in arms},
                    family="routes", default_baseline=baseline, oracle=reference,
                    canonicalize=canonicalize, tolerance=limits(((0., 0.),) * 3))

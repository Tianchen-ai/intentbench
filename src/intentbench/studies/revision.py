"""Research questions evaluated through the same workload runner as performance."""
from dataclasses import replace

from .matrix import Trial
from ..workloads.order import CONTROLS, LENGTHS


ORDER_TARGETS = ("triton", "mojo", "bangc")
# Each control specifies the first wrong coordinate in output zero and
# exactly how many outputs the numerical checker must have examined.
WITNESSES = {
    "linear_rescaling": (65, (0,), 2),
    "restart_emission": (65, (0, 64, 0), 2),
    "reverse_operands": (2, (0, 1), 1),
}


def counterexample(name, case):
    """Predicted (defective, correct) values at the first divergent coordinate."""
    if name == "reverse_operands":
        return 0, 2
    if name == "restart_emission":
        # Four dimensions, each starting at 7, each token adds 1/4.
        return 29., 93.
    if name == "linear_rescaling":
        import math
        n = int(case.removeprefix("T")) - 64
        weight = math.exp(-2.)
        total = 64 * weight + n
        return 1 / total, (64 * weight**2 + n) / total**2
    raise ValueError(name)


def correctness():
    from ..workloads.segment_folds import BOUNDARIES

    for target in ("triton", "cutile", "mojo", "rvv", "bangc"):
        gpu = target in ("triton", "cutile")
        node = "block" if gpu or target == "bangc" else "cpu"
        prefix = "levels/execution/" + node + "::"
        bounds = "bound-segments" if gpu else "bound-projected-segments"
        joint = "joint-moment" if gpu else "join-projected-moments"
        settings = {}
        for label, prune, merge in (("unpruned", False, False), ("joint", False, True),
                                    ("bounded", True, False), ("both", True, True)):
            flags = {prefix + bounds: prune, prefix + joint: merge}
            level = {"optimizations": flags}
            if gpu:
                level["decisions"] = {prefix + "segment-partition": {"candidate": "64x64"}}
            settings[f"intent:{target}@{label}"] = {
                "nodes": {node: level}, "exits": {target: {"options": {"segment_width": 64}}}}
        for n in BOUNDARIES:
            yield Trial("correctness", "visible_prefix", "segment-folds/" + target,
                        f"prefix-{n}", target, f"T{n}", seed=257, check_only=True,
                        configurations=settings)
    for name in (*LENGTHS, *CONTROLS):
        algorithm = CONTROLS.get(name, name)
        for target in ORDER_TARGETS:
            for size in LENGTHS[algorithm]:
                witness = ()
                if name in CONTROLS:
                    start, first, outputs = WITNESSES[name]
                    if size >= start:
                        witness = (outputs, *first)
                yield Trial("correctness", name, "order/" + name, f"T{size}", target, f"T{size}",
                            seed=257, check_only=True, witness=witness)


def record_products():
    # Adjacent pairs isolate grouping (1 -> 4, unchanged inner product) and
    # then local reuse (four independent products -> a four-column product).
    configs = {
        "intent:rvv@" + label: {"exits": {"rvv": {"options": {
            "record_group": columns, "record_tiles": tiles,
        }}}}
        for label, columns, tiles in (("single", 1, False), ("grouped", 4, False),
                                      ("shared", 4, True))
    }
    for name in ("q4_k_decode", "q4_k_prefill"):
        for tier, n, k in (("small", 512, 512), ("medium", 2048, 2048),
                            ("large", 4096, 4096), ("tail", 1027, 4096)):
            yield Trial("attribution", name, "rows/" + name, "single_core", "rvv", tier,
                        seed=3027, parameters=dict(n=n, k=k, varied=tier == "tail"),
                        configurations=configs, baseline="intent:rvv@grouped",
                        check_only=tier == "tail",
                        measurement=dict(method="native", samples=1, warmup=0,
                                         cache="flush", paired_rounds=12))


def partial_products():
    """Vary ownership and the reduction tree independently of the quartet kernel."""

    arms = {
        f"intent:rvv@{outer}-{local}": {"exits": {"rvv": {"options": {
            "record_group": columns, "record_tiles": enabled, "record_partials": True,
        }}}}
        for outer, columns in (("single", 1), ("grouped", 4))
        for local, enabled in (("plain", False), ("partials", True))
    }
    for trial in record_products():
        yield replace(trial, name=trial.name + "-partials",
                      options={"record_product_work": True} if not trial.check_only else trial.options,
                      configurations=arms, baseline=next(iter(arms)))


def statistics():
    from ..workloads.streaming import ATTENTION_OUTPUTS
    gpu = ("1x8x1024x1024x64", "2x8x2048x2048x128",
           "4x32x4096x4096x128", "4x32x4093x4093x128")
    other = ("2x4x257x257x64", "1x4x769x769x64",
             "1x8x1024x1024x64", "1x1x35x257x64")
    for target in ("triton", "cutile", "mojo", "bangc"):
        cuda = target in ("triton", "cutile")
        shapes = gpu if cuda else other
        for tier, case in zip(("small", "medium", "large", "tail"), shapes, strict=True):
            for name in ATTENTION_OUTPUTS:
                # The joint control implements exactly the four-output case.
                # SDPA and the two smaller expressions have separate clocks.
                baseline = "triton:joint" if cuda and name == "attention_statistics" else "torch"
                host = target == "mojo"
                clock = (dict(protocol="host_eager", scope="host_call", method="host",
                              cache="warm", samples=7, warmup_ms=25., paired_rounds=3)
                         if host else dict(paired_rounds=3, cache="flush" if cuda else "warm"))
                yield Trial("generalization", name, "streaming/" + name,
                            case, target, tier, seed=257, baseline=baseline,
                            check_only=tier == "tail", measurement=clock,
                            options={"eager_statistics": True} if host else {})


def statistics_controls():
    """Keep the original comparisons and add an equal-output paired experiment."""
    from .mechanisms import region_config
    from ..workloads.streaming import ATTENTION_OUTPUTS

    eligible = [t for t in statistics() if t.target in ("triton", "cutile")
                and len(ATTENTION_OUTPUTS[t.name]) > 1]
    for t in tuple(eligible):
        if t.name == "attention_statistics" and t.tier == "large":
            eligible.extend((replace(t, case="2x8x4096x4096x128", tier="few-heads"),
                             replace(t, case="4x32x2048x2048x128", tier="many-heads")))
    for t in eligible:
        if t.tier in ("few-heads", "many-heads"):
            # Explanatory cells complete the length/head-count factorial.
            # Keep them separate from the three equally weighted series.
            yield from _matched_control(t)
            continue
        default = "intent:" + t.target
        fixed = {f"{default}@{name}": region_config(t.target, 128, 64, bounded=True, joint=joint)
                 for name, joint in (("separate", False), ("joint", True))}
        yield from _matched_control(t, fixed)


def _matched_control(t, fixed=None):
    fixed = fixed or {}
    yield Trial("generalization", t.name, t.workload, t.case, t.target,
                "matched-" + t.tier, seed=t.seed, baseline="flash:split",
                implementations=("intent:" + t.target, *fixed, "triton:joint", "flash:split"),
                configurations=fixed, options={"schedule_search": {"budget": 12},
                                              "by_members": True},
                measurement=dict(method="cuda_graph", protocol="cuda_external", scope="operator",
                                 cache="flush", paired_rounds=5, warmup=25, samples=50))


def interval_controls():
    for target in ("triton", "cutile"):
        for size in (4096, 4093):
            for span in ("short", "long"):
                case = f"4x32x{size}x{size}x128-{span}"
                yield from _matched_control(Trial(
                    "generalization", "interval_mass", "streaming/interval_mass", case, target,
                    f"{size}-{span}", seed=257))


def decompositions():
    from ..workloads.decomposition import LENGTHS, TARGETS, PATH, participants
    from ..workloads.submitted import INTERVAL_ARMS, INTERVAL_AUTHORS
    from ..workloads.independent_vector import ALTERNATIVES
    from .historical import trials as historical

    # Author study only. The independent historical comparison is unchanged.
    for original in historical():
        if original.target == "mojo" and original.name in INTERVAL_AUTHORS:
            yield Trial("generalization", original.name, "decomposition/" + original.name,
                        "short_intervals", original.target, "decomposition", seed=original.seed,
                        implementations=INTERVAL_ARMS, baseline=INTERVAL_ARMS[0],
                        measurement=dict(original.measurement))
        if original.target == "rvv" and original.name in ALTERNATIVES:
            other, _ = ALTERNATIVES[original.name]
            yield Trial("generalization", original.name, original.workload, original.case,
                        original.target, "decomposition", seed=original.seed,
                        implementations=(other, "intent:rvv"), baseline=other,
                        measurement=dict(original.measurement))
    for target in TARGETS:
        arms = participants(target)
        for tier, length in LENGTHS.items():
            yield Trial("generalization", "gated_delta", PATH, f"T{length}", target, tier,
                        implementations=arms, baseline=arms[0], seed=2171, check_only=tier == "tail",
                        measurement={"paired_rounds": 12, "samples": 5, "cache": "warm"})


def normalization_decompositions():
    """Vary just the author division, retaining the product cases and oracle."""
    from .product import trials as products

    for item in products():
        if item.name != "softmax":
            continue
        original = "intent:" + item.target
        yield Trial("generalization", "softmax_row_scale", item.workload, item.case,
                    item.target, item.tier, parameters=dict(item.parameters),
                    implementations=(original, *item.implementations), baseline=original,
                    seed=item.seed, check_only=item.check_only, measurement=dict(item.measurement))


def application_precision():
    from ..workloads.decomposition import APPLICATION_TARGETS, LENGTHS, PATH, application_pair

    for target in APPLICATION_TARGETS:
        arms = application_pair(target)
        for tier in ("large", "tail"):
            yield Trial("attribution", "gated_delta_application", PATH, f"T{LENGTHS[tier]}",
                        target, tier, implementations=arms, baseline=arms[0], seed=2171,
                        check_only=tier == "tail",
                        measurement={"paired_rounds": 12, "samples": 5, "cache": "warm"})


def decode_decompositions():
    from ..workloads.flashinfer import DECODE_PAIR, authors, build
    case, = build("decode_pair").cases
    for target in ("triton", "cutile"):
        yield Trial("attribution", "paged_decode", DECODE_PAIR, case.name, target, "paired",
                    implementations=authors(target), baseline="flashinfer", seed=7937,
                    measurement=dict(protocol="cuda_external", method="cuda_graph", scope="operator",
                                     cache="flush", samples=100, warmup=25, paired_rounds=3))


def grouped_decompositions():
    from ..workloads.submitted import GROUPED_FORWARD

    yield from forward_decompositions(GROUPED_FORWARD)


def latent_decompositions():
    from ..workloads.submitted import LATENT_FORWARD

    yield from forward_decompositions(LATENT_FORWARD)


def window_decompositions():
    from ..workloads.submitted import WINDOW_FORWARD

    yield from forward_decompositions(WINDOW_FORWARD)


def sink_decompositions():
    from ..workloads.submitted import SINK_FORWARD

    yield from forward_decompositions(SINK_FORWARD)


def host_forward_decompositions():
    from .historical import trials as historical
    from ..workloads.submitted import HOST_SPLIT_FORWARD, forward_authors

    for t in historical():
        if t.target == "mojo" and t.name in HOST_SPLIT_FORWARD:
            yield Trial("attribution", t.name, "decomposition/mojo/" + t.name, t.case, t.target,
                        "paired", implementations=forward_authors(t.name, t.target),
                        baseline=t.baseline, seed=t.seed, measurement=dict(t.measurement))


def paged_decompositions():
    from ..workloads.submitted import PAGED_FORWARD

    yield from forward_decompositions(PAGED_FORWARD, "triton")


def seeded_decompositions():
    from ..workloads.submitted import SEEDED_FORWARD

    yield from forward_decompositions(SEEDED_FORWARD, "triton")


def forward_decompositions(names, source="cutile"):
    from .historical import trials as historical
    from ..workloads.submitted import coordinates, forward_authors

    submitted = [t for t in historical() if t.family == "gpu" and t.tier == source]
    for name in names:
        case, targets = coordinates(source, name)
        for target in targets:
            protocols = [t for t in submitted if (t.name, t.case, t.target) == (name, case, target)]
            if not protocols or any((t.measurement, t.baseline, t.seed) != (
                    protocols[0].measurement, protocols[0].baseline, protocols[0].seed)
                    for t in protocols[1:]):
                raise ValueError(f"missing or conflicting submitted GPU protocols for {name}/{target}")
            original = protocols[0]
            key = name if source == "cutile" else source + "/" + name
            yield Trial("attribution", name, "decomposition/" + key, case, target, "paired",
                        implementations=forward_authors(name, target, source), baseline=original.baseline,
                        seed=original.seed, measurement=dict(original.measurement))


def gradient_decompositions():
    from .historical import trials as historical
    from ..workloads.normalization_backward import GROUP_PAIR, gradient_authors

    # Keep the submitted two-sweep program and its reference in historical.
    for target in ("triton", "cutile"):
        originals = [t for t in historical() if t.family == "gpu" and
                     t.name == "flaggems_group_norm_backward" and t.target == target]
        original = originals[0]
        if any((t.measurement, t.case, t.baseline, t.seed) != (
                original.measurement, original.case, original.baseline, original.seed)
               for t in originals[1:]):
            raise ValueError("inconsistent normalization gradient protocols")
        yield Trial("attribution", original.name, GROUP_PAIR, original.case, target, "paired",
                    implementations=gradient_authors(target), baseline=original.baseline,
                    seed=original.seed, measurement=dict(original.measurement))


def selected_prefill_pair():
    from .historical import trials as historical
    from ..workloads.updates import SPARSE_LABELS, SPARSE_PAIR

    originals = [t for t in historical() if t.family == "gpu" and
                 t.name == "sparse_mla_prefill" and t.tier == t.target == "cutile"]
    if not originals or any((t.case, t.measurement, t.seed, t.baseline) != (
            originals[0].case, originals[0].measurement, originals[0].seed, "cutile")
            for t in originals):
        raise ValueError("missing or incompatible sparse prefill protocols")
    t = originals[0]
    return Trial("attribution", t.name, SPARSE_PAIR, t.case, t.target, "paired",
                 implementations=SPARSE_LABELS, baseline=t.baseline, seed=t.seed,
                 measurement=dict(t.measurement))


def transitions():
    from ..workloads.order import TRANSITIONS, TRANSITION_LENGTHS
    for target in ("triton", "cutile", "mojo", "bangc"):
        for name in TRANSITIONS:
            for n in TRANSITION_LENGTHS:
                yield Trial("generalization", name, "order/" + name, f"events{n}",
                            target, f"T{n}", seed=301, check_only=True)


def trials():
    from .tuning import trials as tuning
    from .mechanisms import (
        causal_descriptors, causal_empty_prefix, checked_products, checked_ranges, checked_transfers,
        grouped_bounds,
        grouped_encoding, grouped_workers, indexed_ranges, prefix_issue, prefix_order, prefix_resources,
        warp_panels,
    )
    yield from correctness()
    yield from normalization_decompositions()
    yield from decode_decompositions()
    yield from grouped_decompositions()
    yield from latent_decompositions()
    yield from window_decompositions()
    yield from sink_decompositions()
    yield from paged_decompositions()
    yield from seeded_decompositions()
    yield from host_forward_decompositions()
    yield from gradient_decompositions()
    yield selected_prefill_pair()
    yield indexed_ranges()
    yield checked_products()
    yield checked_ranges()
    yield checked_transfers()
    yield from prefix_order()
    yield from prefix_order(lookahead=True)
    yield from prefix_issue()
    yield from warp_panels()
    yield from prefix_resources()
    yield from grouped_encoding()
    yield from grouped_bounds()
    yield from grouped_workers()
    yield from statistics()
    yield from statistics_controls()
    yield from interval_controls()
    yield from decompositions()
    yield from application_precision()
    yield from transitions()
    from .mechanisms import (
        causal_native_choices, column_dot_factorial, decoded_panel_factorial, fold_comparisons,
        matrix_issue_factorial, matrix_pair, moment_workers, projection_factorial,
        grouped_panel_factorial, indexed_chain_factorial, indexed_gather_factorial, pointwise_factorial,
        private_panel_factorial, record_factorial, packed_record_factorials,
        projection_packing_factorials, segment_factorials, vector_factorials,
    )

    yield from record_products()
    yield from grouped_panel_factorial()
    yield from partial_products()
    yield from record_factorial()
    yield from packed_record_factorials()
    yield pointwise_factorial()
    yield private_panel_factorial()
    yield indexed_chain_factorial()
    yield indexed_gather_factorial()
    yield column_dot_factorial()
    yield moment_workers()
    yield decoded_panel_factorial()
    yield from projection_packing_factorials()
    yield from vector_factorials()
    yield from projection_factorial()
    yield from fold_comparisons(statistics())
    yield from segment_factorials(statistics())
    yield causal_native_choices()
    yield causal_descriptors()
    yield causal_empty_prefix()
    yield matrix_pair(128)
    yield from matrix_issue_factorial()
    yield matrix_pair(192)
    yield from tuning()

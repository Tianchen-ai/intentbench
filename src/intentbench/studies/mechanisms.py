"""Interventions on fixed author programs. Every pairing shares an oracle and a clock."""
from collections import defaultdict

from .matrix import Trial
from ..harness.timing import has_contention
from ..workloads.submitted import coordinates


BLOCK = "levels/execution/block::"


def grouped_panel_factorial():
    """Cross the number of queries sharing a packed input with the register tile."""
    from ..workloads.segment_folds import GROUPED_LENGTHS

    for tier, case in zip(("small", "medium", "large"), GROUPED_LENGTHS, strict=True):
        settings = {}
        for outer, choice in (("head", "grain-256"), ("group", "shared-256x4-axis1")):
            for local, wide in (("uniform", False), ("mixed", True)):
                settings[f"intent:mojo@{outer}-{local}"] = {
                    "nodes": {"cpu": {"decisions": {
                        "levels/execution/cpu::ordered-owners": {"candidate": choice}}}},
                    "exits": {"mojo": {"options": {
                        "segment_width": 128, "panel_brgemm": False,
                        "wide_register_panels": wide}}},
                }
        yield Trial("attribution", "grouped-panels", "owner-reuse/panels", case,
                    "mojo", tier, configurations=settings, baseline=next(iter(settings)),
                    seed=0, options={"historical_cpu_wait": True},
                    measurement=dict(method="native", protocol="mojo_native", scope="operator",
                                     cache="warm", samples=7, warmup=0, paired_rounds=12))


def grouped_panel_work(trial, rows):
    """Recover work from the selected loop shapes and reject collapsed interventions."""
    from ..workloads.segment_folds import GROUPED_LENGTHS

    keys = GROUPED_LENGTHS[trial.case]
    arms = {r["implementation"]: r for r in rows}
    if len(rows) != 4 or set(arms) != set(trial.configurations):
        raise ValueError("incomplete grouped panel comparison")
    work = []
    for label in trial.configurations:
        row = arms[label]
        selection = row["metadata"].get("selection") or {}
        sweeps = selection.get("member_sweeps") or []
        if len(sweeps) != 1 or row["metadata"].get("author_program") != "grouped_attention":
            raise ValueError("missing executed grouped panel sweep")
        sweep, = sweeps
        group, local = label.partition("@")[2].split("-")
        queries = {"head": 16, "group": 64}[group]
        expected = dict(owners=2*32*16, query_rows=queries, panel_width=128, members=keys,
                        key_depth=128, value_width=128, key_bits=16, value_bits=16)
        if any(sweep.get(k) != v for k, v in expected.items()):
            raise ValueError("grouped input preparation differs from intended arm")
        products = sweep.get("register_products")
        strips = {"uniform": [(128, 2)], "mixed": [(96, 3), (32, 2)]}[local]
        if products != [[queries, n, 128, 8, p, 16] for n, p in strips] * 2:
            raise ValueError("register products differ from intended arm")
        # The full dense traversal packs each contiguous half panel once.
        # These count algorithmic loads, including repeats across owners.
        # DRAM transactions may be lower because of cache hits.
        batches = sweep["owners"] // queries
        width = sweep["panel_width"]
        panels = batches * (keys // width)
        sizes = (sweep["key_depth"], sweep["value_width"])
        bits = (sweep["key_bits"], sweep["value_bits"])
        input_bytes = panels * width * sum(s * b // 8 for s, b in zip(sizes, bits, strict=True))
        tiles = vector_fmas = 0
        for m, n, k, mr, packets, lanes in products:
            tiles += panels * (m // mr) * (n // (packets * lanes))
            vector_fmas += panels * m * n * k // lanes
        work.append(dict(implementation=label, query_rows=queries, panel_width=width, members=keys,
                         owner_batches=batches, key_preparations=panels, value_preparations=panels,
                         input_bytes=input_bytes, packed_bytes=panels * width * sum(sizes) * 4,
                         product_panels=2 * panels, register_tiles=tiles, vector_fmas=vector_fmas,
                         register_products="|".join("x".join(map(str, shape)) for shape in products)))
    return work


def record_factorial():
    """Cross output-loop vectorization with the local summary merge tree."""
    from .historical import trials

    settings = {}
    for outer, vectorize in (("point", False), ("packet", True)):
        for local, tree in (("serial", False), ("tree", True)):
            settings[f"intent:mojo@{outer}-{local}"] = {
                "nodes": {"cpu": {"optimizations": {
                    "levels/execution/cpu::member-vectors": vectorize}}},
                "exits": {"mojo": {"options": {"partial_records": tree}}},
            }
    for t in trials():
        if t.target == "mojo" and t.name in {
            "stable_softmax_online", "streamed_online_softmax_inline",
            "streamed_online_softmax", "streamed_online_softmax_f16",
        }:
            yield Trial("attribution", t.name, t.workload, t.case, t.target,
                        "record", seed=t.seed, configurations=settings,
                        baseline=next(iter(settings)),
                        measurement=dict(t.measurement, paired_rounds=4))


def pointwise_factorial():
    """Hold lane count fixed while crossing DMA overlap with the local map."""
    from .historical import trials

    source = next(t for t in trials() if t.target == "bangc" and t.name == "relu")
    settings = {}
    for outer, overlap in (("serial", False), ("overlap", True)):
        for body, native in (("scalar", False), ("vector", True)):
            settings[f"intent:bangc@{outer}-{body}"] = {
                "exits": {"bangc": {
                    "options": {"pointwise_lookahead": overlap},
                    "optimizations": {"exits/bangc::local-intrinsics": native},
                }},
            }
    return Trial("attribution", source.name, source.workload, source.case, source.target,
                 "pointwise", seed=source.seed, configurations=settings,
                 baseline=source.baseline, measurement=dict(source.measurement, paired_rounds=4))


def private_panel_factorial():
    """Cross host task grain with the contraction on identical packed panels."""
    from .historical import trials

    source = next(t for t in trials()
                  if t.target == "mojo" and t.name == "deepgemm_fp8_2xacc")
    configs = {}
    for outer, grain in (("coarse", 8), ("balanced", 4)):
        for local, prepared in (("inline", False), ("prepared", True)):
            configs[f"intent:mojo@{outer}-{local}"] = {
                "nodes": {"cpu": {"decisions": {
                    "levels/execution/cpu::ordered-owners": {"candidate": f"grain-{grain}"}}}},
                "exits": {"mojo": {"options": {"panel_brgemm": prepared}}},
            }
    return Trial("attribution", source.name, source.workload, source.case, source.target,
                 "private-panel", seed=source.seed, configurations=configs,
                 baseline=next(iter(configs)),
                 measurement=dict(source.measurement, paired_rounds=4))


def indexed_gather_factorial():
    """Cross interval tail handling with signed gather offsets on one fixed view."""
    from .historical import trials

    source = next(t for t in trials() if t.target == "mojo" and t.name == "csr_spmv")
    configs = {}
    for outer, peel in (("masked", False), ("peeled", True)):
        for local, narrow in (("wide", False), ("signed", True)):
            configs[f"intent:mojo@{outer}-{local}"] = {
                "nodes": {"cpu": {"decisions": {
                    "levels/execution/cpu::ordered-owners": {"candidate": "grain-256"}}}},
                "exits": {"mojo": {"options": {
                    "peel_indexed_tails": peel, "dword_gather": narrow}}},
            }
    return Trial("attribution", source.name, source.workload, source.case, source.target,
                 "indexed-gather", seed=source.seed, configurations=configs,
                 baseline=next(iter(configs)),
                 measurement=dict(source.measurement, paired_rounds=4))


def indexed_chain_factorial():
    """Cross resident route grouping with the local additive FP32 product."""
    from .historical import trials

    source = next(t for t in trials()
                  if t.target == "mojo" and t.name == "moe_expert_ffn")
    configs = {}
    for outer, pack in (("rows", False), ("panels", True)):
        for local, prepared in (("inline", False), ("prepared", True)):
            # Keep the deployed packing and workspace rules. A wider outer
            # panel would otherwise rebalance the inline tile from 8x2 to
            # 4x4, silently changing both factors in the same comparison.
            options = {"pack_projections": pack, "panel_brgemm": prepared}
            if not prepared:
                options["panel_register_shape"] = [8, 2]
            configs[f"intent:mojo@{outer}-{local}"] = {
                "exits": {"mojo": {"options": options}},
            }
    return Trial("attribution", source.name, source.workload, source.case, source.target,
                 "indexed-chain", seed=source.seed, configurations=configs,
                 options={"record_projection_work": True},
                 baseline=next(iter(configs)),
                 measurement=dict(source.measurement, paired_rounds=4))


def column_dot_factorial():
    """Cross decoded column residency with the local BF16 pair dot."""
    from .historical import trials

    source = next(t for t in trials()
                  if t.target == "mojo" and t.name == "dequant_bf16_fp4")
    settings = {}
    for outer, blocked in (("stream", False), ("resident", True)):
        for local, pairs in (("widened", False), ("pairs", True)):
            settings[f"intent:mojo@{outer}-{local}"] = {
                "nodes": {"cpu": {"decisions": {
                    "levels/execution/cpu::ordered-owners": {"candidate": "shared-256x4"}}}},
                "exits": {"mojo": {"options": {
                    "block_packed_columns": blocked, "bf16_reduction_pairs": pairs}}},
            }
    return Trial("attribution", source.name, source.workload, source.case, source.target,
                 "column-dot", seed=source.seed, configurations=settings,
                 baseline=next(iter(settings)),
                 measurement=dict(source.measurement, paired_rounds=4))


def decoded_panel_factorial():
    """Hold the physical panels fixed while varying lifetime and local product."""
    source = column_dot_factorial()
    settings = {}
    for outer, reuse in (("repeat", False), ("reuse", True)):
        for local, matrix in (("vector", False), ("matrix", True)):
            settings[f"intent:mojo@{outer}-{local}"] = {
                "nodes": {"cpu": {"decisions": {
                    "levels/execution/cpu::ordered-owners": {"candidate": "shared-256x4"}}}},
                "exits": {"mojo": {"options": {
                    "decoded_panels": True, "reuse_decoded_columns": reuse, "decoded_brgemm": matrix}}},
            }
    return Trial("attribution", source.name, source.workload, source.case, source.target,
                 "decoded-panel", seed=source.seed, configurations=settings,
                 baseline=next(iter(settings)), measurement=dict(source.measurement))


def projection_packing_factorials():
    """Change right-panel lifetime and the local product independently."""
    from .historical import trials

    for source in trials():
        if source.target != "mojo" or source.name not in (
            "quantized_gemm", "w4a8_gemm", "mla_head_query_projection", "mla_head_value_projection",
        ):
            continue
        configs = {}
        for outer, reuse in (("private", False), ("shared", True)):
            for local, prepared in (("inline", False), ("prepared", True)):
                configs[f"intent:mojo@{outer}-{local}"] = {
                    "exits": {"mojo": {"options": {
                        "reuse_projection_rhs": reuse, "panel_brgemm": prepared}}},
                }
        yield Trial("attribution", source.name, source.workload, source.case, source.target,
                    "packed-product", seed=source.seed, configurations=configs,
                    options={"record_projection_work": True},
                    baseline=next(iter(configs)),
                    measurement=dict(source.measurement, paired_rounds=4))


def vector_factorials():
    """Reuse the independent single-core inputs, without changing their baselines."""
    from .historical import trials
    from ..workloads.independent_vector import ATTENTION, LINEAR

    axes = {
        "q4_k_projection": ("record_group", (1, 4), "record_tiles"),
        LINEAR: ("segment_width", (8, 16), "panel_products"),
        ATTENTION: ("segment_width", (8, 16), "panel_products"),
    }
    for t in trials():
        if t.target != "rvv" or t.name not in axes:
            continue
        outer, widths, local = axes[t.name]
        settings = {
            f"intent:rvv@width{width}-{label}": {
                "exits": {"rvv": {"options": {outer: width, local: enabled}}}
            }
            for width in widths
            for label, enabled in (("plain", False), ("native", True))
        }
        yield Trial("attribution", t.name, t.workload, t.case, t.target, "vector128",
                    configurations=settings, baseline=next(iter(settings)),
                    seed=t.seed, measurement=dict(t.measurement))


def host_contrast_clock():
    # An invocation can range from a fraction of a millisecond to one
    # second. Use the runner's native pilot for every arm and every size.
    return dict(method="native", scope="operator", cache="warm", paired_rounds=4,
                warmup=None, samples=None, warmup_ms=25., rep_ms=100.)


def packed_record_factorials():
    """Keep activation preparation and FP32 group order in each timed program."""
    from .product import trials

    for t in trials():
        if t.name != "q4_projection" or t.target != "mojo" or t.check_only:
            continue
        settings = {
            f"intent:mojo@width{width}-{label}": {
                "exits": {"mojo": {"options": {
                    "record_group": width, "record_vnni": True, "record_pairs": pairs,
                }}}
            }
            for width in (1, 4)
            for label, pairs in (("dot4", False), ("pairs", True))
        }
        yield Trial("attribution", t.name, t.workload, t.case, t.target, "record-" + t.tier,
                    parameters=dict(t.parameters), seed=t.seed, configurations=settings,
                    baseline=next(iter(settings)), measurement=host_contrast_clock())


def projection_factorial():
    """Cross activation reuse with the local product, holding host packing fixed."""
    from ..fixtures.projections import SERIES, label
    for target, series, option in (("rvv", "vector", "register_products"),
                                   ("mojo", "host", "panel_brgemm")):
        low, high = ("inline", "brgemm") if series == "host" else ("plain", "prepared")
        fixed = {"pack_projections": True} if series == "host" else {}
        settings = {}
        for outer, share in (("separate", False), ("shared", True)):
            for mode, local in ((low, False), (high, True)):
                settings[f"intent:{target}@{outer}-{mode}"] = {
                    "nodes": {"cpu": {"optimizations": {
                        "levels/execution/cpu::shared-input": share}}},
                    "exits": {target: {"options": {**fixed, option: local}}},
                }
        for tier, shape in zip(("small", "medium", "large", "tail"), SERIES[series], strict=True):
            yield Trial("attribution", "dual-projection", "projections/" + series,
                        label(shape), target, tier, configurations=settings,
                        baseline=f"intent:{target}@separate-{low}", seed=0,
                        check_only=tier == "tail",
                        measurement=(host_contrast_clock() if series == "host" else
                                     dict(method="native", scope="operator", samples=1,
                                          warmup=0, cache="flush", paired_rounds=12)))


def region_config(target, rows, width, *, bounded, joint, pipeline=None):
    # These are independently checked choices: a legal partition of the KIR
    # program, two optimization switches, and a specific downstream launch.
    # Freeze the ordinary H100 launch for the same partition on both arms.
    # Explicit pipeline interventions still override the stage count.
    wide = (rows, width) == (128, 64)
    stages = (3 if wide else 2) if pipeline is None else pipeline
    native = (dict(num_warps=8 if wide else 4, num_stages=stages) if target == "triton"
              else dict(num_ctas=1, occupancy=1))
    flags = {BLOCK + "bound-segments": bounded, BLOCK + "joint-moment": joint}
    decision = {BLOCK + "segment-partition": {"candidate": f"{rows}x{width}"}}
    # A complete prefix with a joint update also permits the compiler
    # to overlap the two panel reads. Hold their order fixed when we
    # attribute gains to traversal, accumulation or downstream settings.
    exits = {target: {"options": {"parallel_panel_reads": False}}}
    return dict(nodes={"block": dict(optimizations=flags, decisions=decision)}, native=native, exits=exits)


def fold_comparisons(coordinates):
    """The same input distribution and visible fields as the algorithm study."""
    for t in coordinates:
        if t.check_only or t.target not in ("mojo", "triton", "cutile"):
            continue
        arms = {}
        if t.target == "mojo":
            # Segment lowering consumes the loop before column interleaving.
            # Isolate that pass on the projected rows, then compare that
            # optimized projection to the complete segmented panel path.
            for label, interleave, products in (
                ("projected", False, False), ("packets", True, False), ("panels", True, True)
            ):
                arms["intent:mojo@" + label] = {"nodes": {"cpu": {
                    "optimizations": {
                        "levels/execution/cpu::interleave-columns": interleave,
                        "levels/execution/cpu::segment-products": products,
                    },
                    "decisions": {"levels/execution/cpu::ordered-owners": {"candidate": "grain-32"}},
                }}}
            measurement = host_contrast_clock()
        else:
            # Triton exposes software pipeline stages. cuTile exposes
            # occupancy instead; retain the same tile and one CTA.
            control = "stages" if t.target == "triton" else "occupancy"
            for outer, bounded in (("full", False), ("pruned", True)):
                for setting in (1, 2):
                    config = region_config(t.target, 64, 128, bounded=bounded,
                                           joint=False, pipeline=setting)
                    if control == "occupancy":
                        config["native"]["occupancy"] = setting
                    arms[f"intent:{t.target}@{outer}-{control}{setting}"] = config
            measurement = dict(method="cuda_graph", protocol="cuda_external",
                               samples=100, warmup=25, cache="flush", paired_rounds=4)
        yield Trial("attribution", t.name, t.workload, t.case, t.target, t.tier,
                    configurations=arms, baseline=next(iter(arms)), seed=t.seed,
                    measurement=measurement)


def segment_work(trial, rows):
    """Cross-check emitted geometry and launch, counting full issued tiles including the diagonal."""
    import re

    dims = tuple(map(int, re.findall(r"\d+", trial.case.split("-fp16")[0])))
    if len(dims) == 4:
        b, h, q, d = dims
        k = q
    else:
        b, h, q, k, d = dims
    arms = {row["implementation"]: row["metadata"] for row in rows}
    if (k != q or q % 128 or d not in (64, 128) or len(rows) != len(arms) or
            set(arms) != set(trial.configurations) | {trial.baseline}):
        raise ValueError("incomplete or unsupported segment comparison")

    work = []
    blocks = b * h * (q // 128)
    for label, config in trial.configurations.items():
        selection = arms[label].get("selection") or {}
        plan = selection.get("runtime_identity") or {}
        native = plan.get("native", {})
        if (arms[label].get("author_program") != "online_attention" or
                plan.get("structures", {}).get(BLOCK + "segment-partition") != "128x128" or
                any(native.get(key) != value for key, value in config["native"].items())):
            raise ValueError("wrong segment program, partition or native launch")
        flags = config["nodes"]["block"]["optimizations"]
        pruned = flags[BLOCK + "bound-segments"]
        tiled = flags[BLOCK + "segment-transfers"]
        options = config.get("exits", {}).get(trial.target, {}).get("options", {})
        if trial.target == "triton":
            transfer = ("host" if options.get("host_descriptors") else "device") if tiled else "pointer"
            latency = None
        else:
            transfer = "tile-permit" if tiled else "tile-forbid"
            latency = 4 if flags[BLOCK + "segment-pipeline"] else 1

        code = selection.get("segment_sites")
        expected = dict(blocks=blocks, diagonal=pruned, guarded=options.get("guard_empty_prefix", False),
                        transfer=transfer, latency=latency, columns=1 + flags[BLOCK + "split-segment-product"],
                        trips=[b * h] * (q // 128) if pruned else [0] * (k // 128) + [blocks])
        if code != expected:
            raise ValueError(f"emitted segment schedule differs from intervention {label}")
        prefix = sum(n * programs for n, programs in enumerate(code["trips"]))
        boundary = blocks if code["diagonal"] else 0
        panels = prefix + boundary
        resources = next((item["observed"] for item in selection.get("native_resources", [])
                          if item.get("row_id") == plan.get("row_id") and item.get("observed")), {})
        sites = selection.get("instruction_sites") or {}
        work.append(dict(implementation=label, blocks=blocks, loop_panels=prefix, diagonal_panels=boundary,
                         zero_trip_blocks=code["trips"][0], guarded=code["guarded"],
                         transfer=code["transfer"], load_latency=code["latency"],
                         stages=native.get("num_stages"), pv_columns=d // code["columns"],
                         score_products=panels, value_products=panels * code["columns"],
                         score_elements=panels * 128 * 128, valid_elements=b * h * q * (q+1) // 2,
                         matrix_flops=4 * panels * 128 * 128 * d,
                         kv_operand_bytes=2 * panels * 128 * d * 2, query_bytes=b*h*q*d*2,
                         output_bytes=b*h*q*d*2, registers_per_thread=resources.get("registers_per_thread"),
                         shared_bytes=resources.get("shared_bytes"),
                         static_shared_bytes=resources.get("static_shared_bytes"),
                         triton_n_spills=resources.get("triton_n_spills"),
                         **{k.lower() + "_sites": sites.get(k) for k in (
                             "HGMMA", "HMMA", "UTMALDG", "UTMASTG", "LDG", "STG", "LDL", "STL")}))
    return work


def segment_factorials(coordinates):
    """Cross causal traversal with one physical choice at a fixed tile and launch."""
    for t in coordinates:
        if t.name != "online_attention" or t.target not in ("triton", "cutile") or t.check_only:
            continue
        for factor, key in (("pipeline", "segment-pipeline"),
                            ("transfer", "segment-transfers"),
                            ("columns", "split-segment-product")):
            arms = {}
            for name, prune in (("full", False), ("pruned", True)):
                for active in (False, True):
                    switches = {"bound-segments": prune, "joint-moment": True,
                                "segment-pipeline": True, "segment-transfers": True,
                                "split-segment-product": False, key: active}
                    native = (dict(num_warps=8, num_stages=3 if switches["segment-pipeline"] else 1)
                              if t.target == "triton" else
                              dict(num_ctas=1, occupancy=1, num_worker_warps=8))
                    arms[f"intent:{t.target}@{name}-{factor}{int(active)}"] = {
                        "nodes": {"block": {
                            "optimizations": {BLOCK + k: v for k, v in switches.items()},
                            "decisions": {BLOCK + "segment-partition": {"candidate": "128x128"}},
                        }},
                        "native": native,
                    }
                    options = {"parallel_panel_reads": False}
                    if t.target == "triton":
                        options.update(guard_empty_prefix=False, host_descriptors=False)
                    arms[f"intent:{t.target}@{name}-{factor}{int(active)}"]["exits"] = {
                        t.target: {"options": options}}
            yield Trial("attribution", "causal-" + factor, t.workload, t.case, t.target, t.tier,
                        options={"record_segment_work": True},
                        configurations=arms, baseline=next(iter(arms)), seed=t.seed,
                        measurement=dict(method="cuda_graph", protocol="cuda_external",
                                         samples=24, warmup=10, cache="flush", paired_rounds=4))


def causal_native_choices():
    """Pair transfer, pipeline depth and column choices with the original tutorial."""
    case, _ = coordinates("triton", "flash_attention_forward")
    choices = {}
    for transfer in (False, True):
        for stages in (2, 3):
            for split in (False, True):
                switches = {"bound-segments": True, "joint-moment": True,
                            "segment-pipeline": True, "segment-transfers": transfer,
                            "split-segment-product": split}
                label = f"tma{int(transfer)}-s{stages}-split{int(split)}"
                choices["intent:triton@" + label] = {
                    "nodes": {"block": {
                        "optimizations": {BLOCK + k: v for k, v in switches.items()},
                        "decisions": {BLOCK + "segment-partition": {"candidate": "128x128"}},
                    }},
                    "native": dict(num_warps=8, num_stages=stages),
                    "exits": {"triton": {"options": {
                        "guard_empty_prefix": False, "host_descriptors": False}}},
                }
    return Trial("attribution", "causal-native", "operators/triton/flash_attention_forward",
                 case, "triton", "large", configurations=choices, baseline="triton", seed=0,
                 measurement=dict(method="cuda_graph", protocol="cuda_external",
                                  samples=25, warmup=10, cache="flush", paired_rounds=4))


def _descriptor_trial(name, schedules):
    case, _ = coordinates("triton", "flash_attention_forward")
    arms = {}
    for outer, bounded, guard in schedules:
        for binding, host in (("device", False), ("host", True)):
            cfg = region_config("triton", 128, 128, bounded=bounded, joint=True)
            cfg["native"] = dict(num_warps=8, num_stages=3)
            cfg["nodes"]["block"]["optimizations"].update({
                BLOCK + "segment-transfers": True,
                BLOCK + "segment-pipeline": True,
                BLOCK + "split-segment-product": False,
            })
            cfg["exits"]["triton"]["options"].update(
                host_descriptors=host, guard_empty_prefix=guard)
            arms[f"intent:triton@{outer}-{binding}"] = cfg
    return Trial("attribution", name, "operators/triton/flash_attention_forward",
                 case, "triton", "large", configurations=arms, baseline="triton", seed=0,
                 options={"record_segment_work": True},
                 measurement=dict(method="cuda_graph", protocol="cuda_external",
                                  samples=25, warmup=10, cache="flush", paired_rounds=4))


def causal_descriptors():
    """Cross the visible prefix with descriptor placement at a fixed launch."""
    return _descriptor_trial("causal-descriptors", (
        ("full", False, False), ("pruned", True, False)))


def causal_empty_prefix():
    """Keep pruning fixed and separate the zero-trip exit from the MMA pipeline."""
    return _descriptor_trial("causal-empty-prefix", (
        ("unguarded", True, False), ("guarded", True, True)))


def _causal_fa3_trials():
    from .historical import trials

    for t in trials():
        if t.family == "table5" and t.tier in ("dense_attention_forward_cuTile",
                                              "flash_attention_forward_Triton"):
            yield t


def _fa3_panel(target, *, outer=False, ahead=False, longest=False, cache=None,
               late=False, fixed=False):
    cfg = region_config(target, 128, 128, bounded=True, joint=True)
    cfg["native"] = (dict(num_warps=8, num_stages=2) if target == "triton" else
                     dict(num_ctas=1, num_worker_warps=8, occupancy=2, opt_level=3))
    cfg["nodes"]["block"]["optimizations"].update({
        BLOCK + "segment-outer-fast": outer,
        BLOCK + "segment-score-lookahead": ahead,
        BLOCK + "segment-longest-first": longest,
        BLOCK + "segment-pipeline": True,
        BLOCK + "segment-transfers": True,
        BLOCK + "split-segment-product": False,
    })
    # Do not change the original prefix order/lookahead arm definitions.
    if cache is None:
        return cfg
    cfg["nodes"]["block"]["optimizations"].update({
        BLOCK + "segment-cache-order": cache,
        BLOCK + "segment-cache-band": cache,
        BLOCK + "segment-late-mass": late,
    })
    if target == "cutile":
        cfg["exits"][target]["options"]["fixed_segment_views"] = fixed
    return cfg


def prefix_order(*, lookahead=False):
    """Cross independent program order on the same two FA3 comparisons."""
    for t in _causal_fa3_trials():
        arms = {}
        geometry = (("direct", False), ("ahead", True)) if lookahead else (("rows", False), ("outer", True))
        for scope, active in geometry:
            for direction, longest in (("ascending", False), ("descending", True)):
                cfg = _fa3_panel(t.target, outer=active and not lookahead,
                                 ahead=active and lookahead, longest=longest)
                arms[f"intent:{t.target}@{scope}-{direction}"] = cfg
        study = "prefix-lookahead" if lookahead else "prefix-order"
        yield Trial("attribution", study, t.workload, t.case, t.target, t.tier,
                    configurations=arms, baseline=t.baseline, seed=t.seed, measurement=dict(t.measurement))


def warp_panels():
    """Cross SM120 warp-level K partitioning with panel transfers."""
    from .historical import trials

    for t in trials():
        if (t.family != "gpu" or t.target != "triton" or t.device_model != "RTX 5090D" or
                t.name not in ("flash_attention_forward", "dense_attention_forward")):
            continue
        arms = {}
        for binding, host in (("lane", False), ("host", True)):
            for product, split in (("full", False), ("split", True)):
                cfg = region_config(t.target, 128, 64, bounded=True, joint=True)
                cfg["nodes"]["block"]["optimizations"].update({
                    BLOCK + "segment-transfers": host, BLOCK + "segment-pipeline": True,
                    BLOCK + "split-segment-product": False,
                })
                cfg["exits"] = {"triton": {"options": {
                    "host_descriptors": host, "split_warp_products": split,
                }}}
                arms[f"intent:triton@{binding}-{product}"] = cfg
        yield Trial("attribution", "warp-panels", t.workload, t.case, t.target, "sm120-" + t.tier,
                    configurations=arms, baseline=t.baseline, seed=t.seed, measurement=dict(t.measurement))


def prefix_issue():
    """Cross CTA traversal with paired local products on the same lookahead loop."""
    for t in _causal_fa3_trials():
        if t.target != "triton":
            continue
        arms = {}
        for direction, longest in (("ascending", False), ("descending", True)):
            for issue, paired in (("native", False), ("paired", True)):
                cfg = _fa3_panel(t.target, ahead=True, longest=longest)
                cfg["exits"] = {"triton": {"options": {
                    "host_descriptors": True, "guard_empty_prefix": True, "paired_warpgroup": paired,
                }}}
                arms[f"intent:triton@{direction}-{issue}"] = cfg
        yield Trial("attribution", "prefix-issue", t.workload, t.case, t.target, t.tier,
                    configurations=arms, baseline=t.baseline, seed=t.seed, measurement=dict(t.measurement))


def prefix_resources():
    """Cross cache-bounded traversal with one target-local issue decision."""
    for t in _causal_fa3_trials():
        triton = t.target == "triton"
        arms = {}
        for order, cache in (("rows", False), ("cache", True)):
            for active, mode in enumerate(("early", "late") if triton else ("dynamic", "fixed")):
                cfg = _fa3_panel(t.target, cache=cache, late=bool(active) and triton,
                                 fixed=bool(active) and not triton)
                arms[f"intent:{t.target}@{order}-{mode}"] = cfg
        yield Trial("attribution", "prefix-resources", t.workload, t.case, t.target, t.tier,
                    configurations=arms, baseline=t.baseline, seed=t.seed, measurement=dict(t.measurement))


def checked_products():
    """Use the checked product author and its ordinary TileGym comparator."""
    from .product import trials

    base, = [t for t in trials() if (t.name, t.target, t.tier) == ("attention", "cutile", "large")]
    arms = {}
    for schedule, prefix in (("masked", False), ("split", True)):
        for operand, ordered in (("ordinary", False), ("ordered", True)):
            arms[f"intent:cutile@{schedule}-{operand}"] = {
                "exits": {"cutile": {"options": {
                    "checked_prefix": prefix, "ordered_product_loads": ordered,
                    "checked_ranges": False,
                }}},
                "native": dict(num_ctas=1, num_worker_warps=8, occupancy=1, opt_level=3),
            }
    return Trial("attribution", "checked-products", base.workload, base.case, base.target, base.tier,
                 parameters=base.parameters, configurations=arms, baseline=base.baseline, seed=0,
                 measurement=dict(method="cuda_graph", protocol="cuda_external", scope="operator",
                                  cache="flush", samples=25, warmup=10, paired_rounds=4))


def _checked_variants(name, variants):
    from dataclasses import replace

    base = checked_products()
    arms = {}
    for schedule, prefix in (("masked", False), ("split", True)):
        for policy, options in variants:
            arms[f"intent:cutile@{schedule}-{policy}"] = {
                "exits": {"cutile": {"options": {
                    "checked_prefix": prefix, "ordered_product_loads": True,
                    "fixed_segment_views": True, **options,
                }}},
                "native": dict(num_ctas=1, num_worker_warps=8, occupancy=1, opt_level=3),
            }
    return replace(base, name=name, configurations=arms)


def checked_ranges():
    """Cross the causal split with zero-trip ranges at fixed layout and issue width."""
    return _checked_variants("checked-ranges", (
        ("branch", dict(checked_ranges=False)),
        ("ranges", dict(checked_ranges=True)),
    ))


def checked_transfers():
    """Keep zero-trip dispatch while changing only inner-loop TMA eligibility."""
    return _checked_variants("checked-transfers", (
        ("ordinary", dict(checked_ranges=True, checked_loop_tma=False)),
        ("tma", dict(checked_ranges=True, checked_loop_tma=True)),
    ))


def indexed_ranges():
    """Pair counted ranges and static index geometry on both decode stages."""
    from ..workloads.flashinfer import build

    case, = build("decode").cases
    arms = {}
    for name, narrow in (("wide", False), ("counted", True)):
        for mode, fixed in (("dynamic", False), ("fixed", True)):
            arms[f"intent:cutile@{name}-{mode}"] = {
                "exits": {"cutile": {"options": {
                    "indexed_range_i32": narrow, "fixed_indexed_views": fixed,
                }}},
                "native": dict(num_ctas=1, occupancy=2, opt_level=3),
            }
    return Trial("attribution", "indexed-ranges", "flashinfer/decode", case.name,
                 "cutile", "decode", configurations=arms, baseline="flashinfer", seed=0,
                 measurement=dict(protocol="cuda_external", method="cuda_graph", scope="operator",
                                  cache="flush", samples=100, warmup=25, paired_rounds=4))


def _grouped_encoding(*, bounds):
    from ..workloads.updates import path

    name = "fp8_groupwise_quantize"
    case, _ = coordinates("triton", name)
    for target in ("triton", "cutile"):
        native = dict(num_warps=8, num_stages=1) if target == "triton" else dict(num_ctas=1, occupancy=4)
        arms = {}
        for rows in (8, 16):
            for convert in (False, True):
                label = "native" if convert else "software"
                if bounds:
                    label = "bounded" if convert else "unrestricted"
                arms[f"intent:{target}@groups{rows}-{label}"] = {
                    "nodes": {"block": {
                        "decisions": {BLOCK + "ordered-owners": {"candidate": f"owners-{rows}"}},
                        "optimizations": {BLOCK + "native-e4m3-encoding": bounds or convert},
                    }},
                    "exits": {target: {"options": {"bounded_e4m3": bounds and convert}}},
                    "native": native,
                }
        trial = "grouped-bounds" if bounds else "grouped-encoding"
        yield Trial("attribution", trial, path("triton", name), case, target,
                    "large", configurations=arms, baseline="triton", seed=0,
                    measurement=dict(method="cuda_graph", protocol="cuda_external",
                                     samples=25, warmup=10, cache="flush", paired_rounds=4))


def grouped_encoding():
    """Cross the number of groups per program with the FP8 encoding arithmetic."""
    yield from _grouped_encoding(bounds=False)


def grouped_bounds():
    """At fixed native conversion, vary whether the clamp discharges overflow."""
    yield from _grouped_encoding(bounds=True)


def grouped_workers():
    """Measure dependent scale division and worker count on the same complete strip."""
    from dataclasses import replace

    for base in grouped_bounds():
        target = base.target
        arms = {}
        for wide in (False, True):
            if target == "triton":
                workers = 16 if wide else 8
                native = dict(num_warps=workers, num_stages=1)
            else:
                workers = 8 if wide else "sdk"
                native = dict(num_ctas=1, occupancy=4, opt_level=3)
                if wide:
                    native["num_worker_warps"] = workers
            for exact in (False, True):
                mode = "multiply" if exact else "divide"
                arms[f"intent:{target}@workers{workers}-{mode}"] = {
                    "nodes": {"block": {"decisions": {
                        BLOCK + "ordered-owners": {"candidate": "owners-16"},
                    }}},
                    "exits": {target: {"options": {
                        "wide_group_workers": wide, "exact_constant_division": exact, "bounded_e4m3": True,
                    }}},
                    "native": native,
                }
        yield replace(base, name="grouped-workers", configurations=arms)


def crossed_arms(trial):
    """Return cells in (00, 01, 10, 11) order, independently of launch order."""
    if trial.family != "attribution":
        return None
    if len(trial.configurations) == 4:
        return list(trial.configurations)
    if trial.name == "gated_delta_application" and len(trial.implementations) == 4:
        from ..workloads.decomposition import APPLICATION_ARMS, PATH, application_pair

        labels = application_pair(trial.target)
        if trial.workload != PATH or set(trial.implementations) != set(labels):
            raise ValueError("unrecognized application participants")
        cells = {(first, narrow): arm for arm, (_, narrow, first) in
                 zip(labels, APPLICATION_ARMS, strict=True)}
        return [cells[first, narrow] for first in (False, True) for narrow in (False, True)]
    return None


def crossed_effects(trial, rows):
    """Compute the two conditional effects and their interaction by round."""
    labels = crossed_arms(trial)
    if labels is None:
        return None
    from .replay import paired_ratio
    indexed = {r["implementation"]: r for r in rows}
    # An external comparator participates in every timed round. It is
    # validated with all four arms, then excluded from the factorial ratios.
    expected = set(labels)
    if trial.baseline:
        expected.add(trial.baseline)
    if len(rows) != len(expected) or set(indexed) != expected or any(
            r.get("status") != "passed" or r.get("correctness") != "passed" or not r.get("speedup")
            for r in rows):
        return None
    verify = {"grouped-panels": grouped_panel_work, "matrix-issues": matrix_issue_work}.get(trial.name)
    if trial.options.get("record_segment_work"):
        verify = segment_work
    if trial.options.get("record_product_work"):
        from .records import record_work
        verify = record_work
    if trial.options.get("record_projection_work"):
        from .projections import projection_work
        verify = projection_work
    if verify:
        try:
            verify(trial, rows)
        except ValueError:
            return None
    order = list(range(trial.measurement["paired_rounds"]))
    if any([r["round"] for r in row["metadata"].get("rounds", [])] != order for row in rows):
        return None
    if trial.name == "gated_delta_application":
        from ..workloads.decomposition import application_options

        for i, label in enumerate(labels):
            meta = indexed[label]["metadata"]
            expected = application_options(bool(i % 2), bool(i // 2))
            if (meta.get("author_program") != "chunk_gated_delta" or
                    meta.get("author_options") != expected):
                raise ValueError("application arm disagrees with recorded author choices")
    rounds = [indexed[k]["metadata"]["rounds"] for k in labels]
    a, b, c, d = [[r["median_ms"] for r in group] for group in rounds]
    # The application study varies two choices by the author. Keep its
    # effect labels separate from schedule and microkernel interventions.
    names = (("beta_first_fp32", "beta_first_bf16", "bf16_decay_first", "bf16_beta_first")
             if trial.name == "gated_delta_application"
             else ("outer_low", "outer_high", "local_full", "local_shared"))
    effects = {name: paired_ratio(x, y) for name, (x, y) in zip(
        names, ((a, c), (b, d), (a, b), (c, d)), strict=True)}
    return dict(arms=labels, **effects,
                interaction=paired_ratio([x / y for x, y in zip(b, d, strict=True)],
                                         [x / y for x, y in zip(a, c, strict=True)]),
                contention=any(has_contention(r["metadata"]) for r in rows))


def cooperative(depth, overlap):
    # The submitted dimensions describe one compute core's output. All
    # cores keep the same shared B slab schedule in both arms.
    tile = f"256x256x{depth}"
    return {
        "nodes": {
            "block": {"decisions": {BLOCK + "contraction": {"candidate": tile}}},
            "dsa": {"decisions": {"levels/storage/dsa::panel-supply":
                                   {"candidate": "shared-rhs-16"}}},
        },
        "exits": {"bangc": {"options": {"matrix_lookahead": overlap}}},
    }


def matrix_issue_factorial():
    """Keep each supplied tile fixed and change only its local instruction height."""
    case, _ = coordinates("bangc", "dense_gemm")
    for depth in (128, 192):
        settings = {}
        for outer, overlap in (("serial", False), ("overlap", True)):
            for local, split in (("halves", True), ("full", False)):
                cfg = cooperative(depth, overlap)
                cfg["exits"]["bangc"]["options"]["split_matrix_rows"] = split
                settings[f"intent:bangc@{outer}-{local}"] = cfg
        yield Trial("attribution", "matrix-issues", "operators/bangc/dense_gemm", case,
                    "bangc", f"k{depth}", seed=0, options={"record_matrix_issues": True},
                    configurations=settings, baseline=next(iter(settings)),
                    measurement=dict(method="native", cache="warm", samples=10,
                                     warmup=0, paired_rounds=4))


def matrix_issue_work(trial, rows):
    """Separate program sites from dynamic counts for the complete cluster schedule."""
    import re

    match = re.fullmatch(r"M(\d+)-N(\d+)-K(\d+)-fp16", trial.case)
    if not match:
        raise ValueError("unrecognized matrix geometry")
    m, n, k = map(int, match.groups())
    depth = int(trial.tier.removeprefix("k"))
    arms = {r["implementation"]: r for r in rows}
    if len(rows) != 4 or set(arms) != set(trial.configurations):
        raise ValueError("incomplete matrix issue comparison")
    groups = {}
    work = []
    for label in trial.configurations:
        row = arms[label]
        outer, local = label.partition("@")[2].split("-")
        selection = row["metadata"].get("selection") or {}
        plan = selection.get("runtime_identity", {}).get("structures", {})
        code = selection.get("matrix_issues") or {}
        if (row["metadata"].get("author_program") != "gemm" or
                plan.get(BLOCK + "contraction") != f"256x256x{depth}" or
                plan.get("levels/storage/dsa::panel-supply") != "shared-rhs-16" or
                code.get("participants") != 16 or m % 1024 or n % 256 or
                code.get("launch_tiles") != m//1024 * (n//256)):
            raise ValueError("wrong matrix supply or launch geometry")
        if (code.get("async_inputs", 0) > 0) != (outer == "overlap"):
            raise ValueError("matrix transfer intervention did not take effect")
        supply = {k: v for k, v in code.items() if k != "issues"}
        if supply != groups.setdefault(outer, supply):
            raise ValueError("local issue changed matrix supply")
        height = 128 if local == "halves" else 256
        issues = code.get("issues", [])
        if ({tuple(shape[:3]) for shape in issues} !=
                {(height, 256, d) for d in (depth, k % depth) if d} or
                sum(shape[3] for shape in issues) != code.get("filter_sites", 0) * (256//height)):
            raise ValueError("matrix instruction geometry differs from intended arm")
        panels = code["launch_tiles"] * 4 * ((k + depth - 1) // depth)
        work.append(dict(implementation=label, **supply, instruction_rows=height,
                         panel_products=panels, matrix_issues=panels * (256 // height),
                         tail_depth=k % depth, activation_bytes=m*k*(n//256)*2,
                         shared_rhs_bytes=code["launch_tiles"]*k*256*2))
    return work


def matrix_pair(depth, records=()):
    case, _ = coordinates("bangc", "dense_gemm")
    settings = {f"intent:bangc@{k}": cooperative(depth, k == "on") for k in ("off", "on")}
    return Trial("passes" if records else "attribution", "matrix-pipeline",
                 "operators/bangc/dense_gemm", case, "bangc", f"k{depth}",
                 configurations=settings, baseline="intent:bangc@off", seed=0,
                 records=records, device_model="MLU370" if records else None,
                 measurement=dict(method="native", cache="warm", samples=10,
                                  warmup=0, paired_rounds=1 if records else 4))


def training_pair(target, device, keys):
    def configuration(enabled):
        if target in ("mojo", "rvv"):
            return {"exits": {target: {"options": {"partial_moments": enabled}}}}
        if target == "bangc":
            return {"nodes": {"block": {"optimizations": {BLOCK + "partial-moments": enabled}}}}
        native = ({"num_warps": 4, "num_stages": 2} if target == "triton"
                  else {"num_ctas": 1, "occupancy": 1, "num_worker_warps": 4})
        return {"nodes": {"block": {"optimizations": {BLOCK + "partial-moments": enabled}}},
                "native": native}

    settings = {f"intent:{target}@{k}": configuration(k == "on") for k in ("off", "on")}
    case = {"mojo": "host", "rvv": "vector", "bangc": "device"}.get(target, "cuda")
    if case == "cuda":
        measure = dict(method="cuda_event", protocol="cuda_external", cache="flush",
                       samples=200, warmup=25, paired_rounds=2)
    elif case == "device":
        measure = dict(method="native", cache="warm", samples=10, warmup=0, paired_rounds=1)
    elif case == "host":
        # The archived training comparison calls the public allocating
        # entry and restores both running statistics before each call.
        measure = dict(method="host", protocol="host_eager", scope="host_call",
                       cache="warm", samples=7, warmup_ms=25., paired_rounds=12)
    else:
        measure = dict(method="native", cache="flush", samples=1, warmup=0, paired_rounds=12)
    return Trial("passes", "welford", "training/" + case, case, target, "paired",
                 configurations=settings, baseline=f"intent:{target}@off", seed=0,
                 records=keys, device_model=device, measurement=measure)


def moment_workers():
    """Hold the owner mapping fixed across two worker widths and two reduction trees."""
    base = training_pair("cutile", None, ())
    arms = {}
    for workers in (4, 8):
        for name, cfg in base.configurations.items():
            native = dict(cfg["native"], num_worker_warps=workers)
            arms[f"{name}-{workers}"] = dict(cfg, native=native)
    return Trial("attribution", "moment-workers", base.workload, base.case, base.target,
                 "horizontal", configurations=arms, baseline=next(iter(arms)), seed=base.seed,
                 measurement=dict(base.measurement, paired_rounds=4))


def projected_pair(mechanism, device, target, case, records):
    from ..fixtures.segment_folds import SHAPES

    if case not in SHAPES:
        raise ValueError("unknown projected segment shape")
    node = "block" if target == "bangc" else "cpu"
    prefix = f"levels/execution/{node}::"
    width = {"mojo": 128 if mechanism == "prune" else 64, "rvv": 16, "bangc": 64}[target]
    if target == "mojo":
        measure = dict(method="host", protocol="host_eager", cache="warm", samples=1,
                       warmup=1, paired_rounds=12, scope="host_call")
    elif target == "rvv":
        measure = dict(method="native", cache="flush", samples=1, warmup=0,
                       paired_rounds=12, scope="operator")
    else:
        measure = dict(method="native", cache="warm", samples=10, warmup=0,
                       paired_rounds=1, scope="operator")
    settings = {}
    for arm in ("off", "on"):
        opt = {prefix + "bound-projected-segments": mechanism == "joint" or arm == "on",
               prefix + "join-projected-moments": mechanism == "joint" and arm == "on"}
        # Without a fixed grain the full traversal may batch two rows while
        # the bounded traversal runs them separately, changing a second factor.
        family, candidate = (("ordered-owners", "grain-256") if node == "cpu" else
                             ("ordered-owners", "owners-32"))
        settings[f"intent:{target}@{arm}"] = {
            "nodes": {node: {"optimizations": opt, "decisions": {
                prefix + family: {"candidate": candidate}}}},
            "exits": {target: {"options": {"segment_width": width}}},
        }
    return Trial("passes", mechanism, "segment-folds/" + target, case, target,
                 "paired", configurations=settings, baseline=f"intent:{target}@off",
                 seed=0, records=records, device_model=device, measurement=measure)


def history_pairs(records):
    paired = defaultdict(dict)
    for r in records:
        if r.source != "passes":
            continue
        key = r.kernel, r.device, r.target, r.case
        if r.corpus in paired[key]:
            raise ValueError(f"duplicate arm for {key}")
        paired[key][r.corpus] = r.key
    for (mechanism, device, target, case), original in paired.items():
        if set(original) != {"on", "off"}:
            raise ValueError(f"incomplete original pair for {mechanism}/{target}")
        if mechanism == "input-reuse" and target == "mojo":
            from ..workloads.segment_folds import GROUPED_CASE
            if case != GROUPED_CASE or device != "x86":
                raise ValueError("mismatched grouped input geometry")
            settings = {}
            for arm, choice in (("off","grain-256"), ("on","shared-256x4-axis1")):
                settings["intent:mojo@" + arm] = {
                    "nodes": {"cpu": {"decisions": {
                        "levels/execution/cpu::ordered-owners": {"candidate": choice}}}},
                    "exits": {"mojo": {"options": {"segment_width": 128}}},
                }
            yield Trial("passes", mechanism, "owner-reuse/grouped", case, target, "paired",
                        configurations=settings, baseline="intent:mojo@off", seed=0,
                        records=(original["off"],original["on"]), device_model=device,
                        measurement=dict(method="host", protocol="host_eager", cache="warm",
                                         samples=1, warmup=1, paired_rounds=20, scope="host_call"))
        if mechanism in ("prune", "joint") and target in ("rvv", "mojo", "bangc"):
            yield projected_pair(mechanism, device, target, case, (original["off"], original["on"]))
        if mechanism == "welford" and target in ("triton", "cutile", "mojo", "rvv", "bangc"):
            if case != "B32-C64-S4096-f16":
                raise ValueError("mismatched training geometry")
            yield training_pair(target, device, (original["off"], original["on"]))
        if mechanism == "shared-input" and target in ("mojo", "rvv"):
            from ..fixtures.projections import GEOMETRIES, label
            kind = "host" if target == "mojo" else "vector"
            if case != label(GEOMETRIES[kind]):
                raise ValueError("shared input projections disagree with the registered geometry")
            configs = {f"intent:{target}@{arm}": {
                "nodes": {"cpu": {"optimizations": {
                    "levels/execution/cpu::shared-input": arm == "on"}}}
            } for arm in ("off", "on")}
            yield Trial("passes", mechanism, "projections/" + kind, case, target,
                        "paired", configurations=configs, baseline=f"intent:{target}@off",
                        seed=0, records=(original["off"], original["on"]), device_model=device,
                        options={"public_entry": True} if kind == "host" else {},
                        measurement=(dict(method="host", protocol="host_eager", scope="host_call",
                                          samples=7, cache="warm", warmup_ms=25., paired_rounds=12)
                                     if kind == "host" else
                                     dict(method="native", cache="flush",
                                          samples=1, warmup=0, paired_rounds=12)))
        if mechanism == "shared-input" and target == "bangc":
            from ..fixtures.projections import GEOMETRIES, label
            if case != label(GEOMETRIES["device"]):
                raise ValueError("shared input projections disagree with the MLU geometry")
            settings = {
                f"intent:bangc@{arm}": {"nodes": {"block": {
                    "optimizations": {BLOCK + "shared-input": arm == "on"},
                    "decisions": {BLOCK + "contraction": {"candidate": "128x64x256"}},
                }}}
                for arm in ("off", "on")
            }
            yield Trial("passes", mechanism, "projections/device", case, target, "paired",
                        configurations=settings, baseline="intent:bangc@off", seed=0,
                        device_model=device, records=(original["off"], original["on"]),
                        measurement=dict(method="native", cache="warm", samples=10,
                                         warmup=0, paired_rounds=1))
        if mechanism == "shared-input" and target in ("triton", "cutile"):
            from ..fixtures.projections import GEOMETRIES, label
            if case != label(GEOMETRIES["cuda"]):
                raise ValueError("shared input projections disagree with the registered geometry")
            tile = "64x32x32" if target == "triton" else "64x128x64"
            native = ({"num_warps": 4, "num_stages": 2} if target == "triton"
                      else {"num_ctas": 1, "occupancy": 1})
            settings = {f"intent:{target}@{arm}": {
                "nodes": {"block": {"optimizations": {BLOCK + "shared-input": arm == "on"},
                                    "decisions": {BLOCK + "contraction": {"candidate": tile}}}},
                "native": native,
            } for arm in ("off", "on")}
            if target == "triton":
                # Both submitted arms used USE_TENSOR_DESCRIPTOR=0. Retain
                # their transfer method without changing runtime device facts.
                for config in settings.values():
                    config["exits"] = {"triton": {"options": {"matrix_descriptors": False}}}
            yield Trial("passes", "shared-input", "projections/cuda", case, target,
                        "paired", configurations=settings, baseline=f"intent:{target}@off",
                        seed=0, records=(original["off"], original["on"]),
                        device_model=device,
                        measurement=dict(protocol="cuda_external", method="cuda_graph",
                                         cache="flush", samples=200, warmup=25,
                                         paired_rounds=2))
        if mechanism == "matrix-pipeline" and device == "MLU370":
            bound_case, _ = coordinates("bangc", "dense_gemm")
            if case != bound_case.replace("-fp16", "-f16;tile256x256x192"):
                raise ValueError("matrix pipeline workload differs from the source geometry")
            yield matrix_pair(192, (original["off"], original["on"]))
        if device == "H100" and mechanism in ("prune", "joint"):
            bound_case, _ = coordinates("triton", "flash_attention_forward")
            if bound_case.replace("-fp16-", "-f16-") != case:
                raise ValueError(f"incompatible input for {mechanism}/{target}")
            layout = (128, 64) if mechanism == "prune" else (64, 128)
            settings = {
                f"intent:{target}@{state}": region_config(
                    target, *layout, bounded=state == "on" or mechanism == "joint",
                    joint=mechanism == "prune" or state == "on")
                for state in ("off", "on")
            }
            yield Trial("passes", mechanism, "operators/triton/flash_attention_forward",
                        bound_case, target, "paired", configurations=settings,
                        baseline=f"intent:{target}@off", seed=0, device_model=device,
                        records=(original["off"], original["on"]),
                        measurement=dict(protocol="cuda_external", method="cuda_graph", cache="flush",
                                         samples=200, warmup=25, paired_rounds=2))

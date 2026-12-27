"""Check source bindings and output ABI without requiring the accelerator SDKs."""

import numpy as np
import pytest
from types import SimpleNamespace

from intentbench.studies.archive import catalog, complete_gpu
from intentbench.studies.historical import trials, unbound
from intentbench.workloads.vector_rows import build
from intentbench.studies.matrix import selection


def test_product_softmax_has_an_independent_elementwise_control():
    from intentbench.studies import product, revision
    from intentbench.loading import load_workload

    cases = {(t.target, t.tier): t for t in product.trials() if t.name == "softmax"}
    pairs = list(revision.normalization_decompositions())
    assert len(cases) == len(pairs) == 12
    for pair in pairs:
        trial = cases[pair.target, pair.tier]
        assert trial.baseline == product.COMPARISONS["softmax"][pair.target]
        assert pair.parameters == trial.parameters and pair.case == trial.case
        assert pair.seed == trial.seed and pair.measurement == trial.measurement
        assert pair.check_only == trial.check_only == (trial.tier == "tail")
        assert pair.implementations == (pair.baseline, *trial.implementations)
        impls = load_workload(pair.workload).implementations
        assert [impls[a].prepare.args[0] for a in pair.implementations] == [
            "softmax", "softmax_row_scale"]


def test_pool_window_bounds_and_first_physical_index():
    torch = pytest.importorskip("torch")
    from intentbench.references.algebra import evaluate
    for h, w in ((1, 1), (2, 5), (9, 14)):
        x = torch.zeros((2, 3, h, w), dtype=torch.float16)
        x[0, 0].fill_(-torch.inf)
        x[1, 0, -1, -1] = 3
        expected = torch.nn.functional.max_pool2d(x, 3, 2, 1, return_indices=True)
        actual = evaluate("flaggems_max_pool2d_with_indices", (x,))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(evaluate("max_pool2d", (x,)), expected[0], atol=0, rtol=0)


def test_all_original_coordinates_resolve_their_exact_case_and_participants():
    from intentbench.model import Environment, Measurement
    from intentbench.service import resolve_workload
    from intentbench.studies.matrix import DEVICES

    assert not unbound()
    args = SimpleNamespace(seed=0, timeout=600, check_reference=True)
    for trial in trials():
        device = DEVICES[trial.target]
        env = Environment(device="cuda:0" if device=="cuda" else device)
        req = trial.request(args, env, Measurement())
        work = resolve_workload(req)
        assert work.oracle is not None
        assert set(req.implementations) <= set(work.implementations)
        assert req.cases[0] in {c.name for c in work.cases}


def test_selected_prefill_keeps_historical_rounding_and_pairs_a_new_author():
    from intentbench.loading import load_workload
    from intentbench.studies.revision import selected_prefill_pair

    pair = selected_prefill_pair()
    historical = [t for t in trials() if t.name == pair.name and t.family == "gpu"]
    assert len(historical) == 2 and not pair.records
    work = load_workload(pair.workload)
    for trial in historical:
        original = load_workload(trial.workload)
        assert (trial.measurement, trial.case, trial.seed, trial.baseline) == (
            pair.measurement, pair.case, pair.seed, "cutile")
        assert original.inputs.args == work.inputs.args and original.oracle.args == work.oracle.args
        assert original.tolerance == work.tolerance
        assert original.implementations["cutile"].prepare.args == work.implementations["cutile"].prepare.args
        assert original.implementations["intent:cutile"].prepare.args[2].author == (
            "token_sparse_mla_value_prefill")
    assert [work.implementations[k].prepare.args[0].symbol for k in pair.implementations] == [
        "token_sparse_mla_value_prefill", "indexed_latent_fold"]


def test_source_coordinates_are_disjoint():
    entries = list(trials())
    keys = [k for t in entries for k in t.records] + [r.key for r in unbound()]
    assert sorted(keys) == sorted(r.key for r in catalog())
    assert len(entries) == len({t.path for t in entries})
    assert len(complete_gpu(catalog())) == 76
    assert {t.target for t in entries} == {"triton", "cutile", "mojo", "bangc", "rvv"}
    assert sum(t.family == "riscv" for t in entries) == 6


@pytest.mark.parametrize("device, expected", [("cuda", "cuda:0"), ("cuda:1", "cuda:1")])
def test_paired_request_preserves_device_ordinal(device, expected):
    from intentbench.model import Environment, Measurement
    trial = next(t for t in trials() if t.family == "gpu" and t.name == "fused_softmax")
    args = SimpleNamespace(timeout=600, seed=0, check_reference=True)
    req = trial.request(args, Environment(device=device), Measurement())
    assert req.environment.device == expected
    assert len(req.implementations) == 2


def test_gpu_rounds_may_repeat_both_orders_without_changing_other_controls():
    from dataclasses import replace

    trial = next(t for t in trials() if t.family == "gpu" and t.name == "fused_softmax")
    env = SimpleNamespace(device="cuda:0")
    args = SimpleNamespace(suite="historical", model=trial.device_model, target=None, variants=False,
                           param=None, baseline=None, family=None, case=None, select=None,
                           tier=None, plan=True, paired_rounds=0)
    assert list(selection(args, [trial], env, ())) == [trial]
    args.paired_rounds = 4
    extended, = selection(args, [trial], env, ())
    assert extended == replace(trial, measurement=dict(trial.measurement, paired_rounds=4))
    for args.paired_rounds in (-2, 1, 3):
        with pytest.raises(ValueError, match="complete pairs"):
            list(selection(args, [trial], env, ()))


def test_launch_boundary_is_prescribed_by_the_comparison():
    for trial in trials():
        measurement = trial.measurement
        if trial.family == "gpu":
            assert measurement["protocol"] == "cuda_external"
            assert trial.device_model in {"RTX 5090D", "H100"}
            assert trial.baseline == trial.tier
        if trial.baseline == "torch" and trial.family == "cpu":
            assert measurement["scope"] == "host_call"
            assert measurement["protocol"] == "host_eager"


def test_cpu_projection_pair_switches_only_common_input():
    from intentbench.loading import load_workload
    for target in ("mojo", "rvv"):
        pair, = (t for t in trials() if t.name == "shared-input" and t.target == target)
        assert len(pair.records) == 2
        assert pair.case == load_workload(pair.workload).cases[0].name
        assert pair.baseline == f"intent:{target}@off"
        for arm, config in pair.configurations.items():
            assert config == {"nodes": {"cpu": {"optimizations": {
                "levels/execution/cpu::shared-input": arm.endswith("@on")}}}}


def test_flashinfer_protocols_and_original_population():
    from intentbench.loading import load_workload
    from intentbench.workloads.flashinfer import COMPARISONS
    group = [t for t in trials() if t.family == "table5"]
    assert len(group) == 20
    assert {t.records[0] for t in group} == {r.key for r in catalog() if r.source == "table5"}
    for entry in group:
        w = load_workload(entry.workload)
        assert w.cases[0].name == entry.case
        assert set(w.implementations) == {"intent:triton", "intent:cutile", "flashinfer"}
        assert entry.baseline == w.default_baseline == "flashinfer"
        spec = COMPARISONS[entry.tier]
        if spec.backend.startswith("fa"):
            assert spec.backend == ("fa3" if entry.device_model == "H100" else "fa2")
        assert entry.measurement["method"] == ("cuda_event" if spec.backend == "cudnn" else "cuda_graph")
        assert entry.measurement["samples"] == 100
        assert entry.measurement["paired_rounds"] == 3


def test_decode_pair_preserves_historical_coordinates():
    from intentbench.loading import load_workload
    from intentbench.studies.revision import decode_decompositions
    from intentbench.workloads.flashinfer import COMPARISONS, paired_decode_inputs
    from intentbench.workloads.submitted import OPERATORS

    historical = [t for t in trials() if t.family == "table5" and t.tier == "decode"]
    assert len(historical) == 2 and {t.seed for t in historical} == {0}
    assert COMPARISONS["decode"].spec.author == "paged_online_decode"
    assert OPERATORS["triton"]["splitk_paged_attention"].author == "splitk_paged_online_decode"
    pairs = list(decode_decompositions())
    assert len(pairs) == 2
    for pair in pairs:
        old = next(t for t in historical if pair.target == t.target)
        assert pair.case == old.case and pair.measurement == old.measurement
        assert pair.seed == 7937 and pair.baseline == old.baseline == "flashinfer"
        assert not pair.records and pair.workload != old.workload
        group = load_workload(pair.workload)
        assert group.inputs is paired_decode_inputs
        assert (group.tolerance.atol, group.tolerance.rtol) == (.02, .01)
        assert pair.implementations == tuple(
            f"intent:{pair.target}@{name}" for name in ("paged_decode", "paged_online_decode"))
        assert all(label in group.implementations for label in pair.implementations)


def test_paged_author_pairs_cross_precision_only_within_the_same_protocol():
    from intentbench.loading import load_workload
    from intentbench.studies.revision import paged_decompositions
    from intentbench.workloads.submitted import OPERATORS

    names = {"paged_gqa_decode": "paged_online_decode", "splitk_paged_attention": "splitk_paged_online_decode"}
    historical = [t for t in trials() if t.family == "gpu" and t.tier == "triton" and t.name in names]
    assert len(historical) == 8
    cases = list(paged_decompositions())
    assert len(cases) == 4
    for pair in cases:
        assert not pair.records and pair.target in ("triton", "cutile")
        assert OPERATORS["triton"][pair.name].author == names[pair.name]
        spec = OPERATORS["triton"][pair.name]
        assert spec.dtype == "float16" and spec.shape == (16, 32, 8, 128, 8192, 16, 8)
        group = load_workload(pair.workload)
        assert pair.workload == "decomposition/triton/" + pair.name
        writers = ("paged_decode", "paged_online_decode")
        if pair.name == "splitk_paged_attention":
            writers = ("splitk_paged_gqa_decode", "splitk_paged_online_decode", *writers)
        assert pair.implementations == tuple(f"intent:{pair.target}@{label}" for label in writers)
        for label, author in zip(pair.implementations, writers, strict=True):
            assert group.implementations[label].prepare.args[0].author == author
        originals = [t for t in historical if (t.name, t.target) == (pair.name, pair.target)]
        assert len(originals) == 2
        for old in originals:
            current = load_workload(old.workload)
            assert (pair.case, pair.seed, pair.measurement) == (old.case, old.seed, old.measurement)
            assert pair.baseline == old.baseline == "triton"
            assert group.inputs.args == current.inputs.args
            assert group.oracle.args == current.oracle.args
            assert group.tolerance == current.tolerance
            assert group.implementations["triton"].prepare.args == current.implementations["triton"].prepare.args


def test_gradient_schedules_keep_the_historical_sweeps_and_upstream_reference():
    from intentbench.loading import load_workload
    from intentbench.studies.revision import gradient_decompositions

    pairs = list(gradient_decompositions())
    assert {t.target for t in pairs} == {"triton", "cutile"}
    for t in pairs:
        base = [orig for orig in trials() if orig.name == t.name and orig.target == t.target]
        assert len(base) == 2 and not t.records
        assert all((orig.case, orig.seed, orig.measurement, orig.baseline) ==
                   (t.case, t.seed, t.measurement, t.baseline) for orig in base)
        assert all(not orig.implementations and orig.workload == "gradients/triton/" + t.name
                   for orig in base)
        original = load_workload(base[0].workload)
        assert set(original.implementations) == {"intent:triton", "intent:cutile", "triton"}
        assert t.implementations == (f"intent:{t.target}@group_norm_backward",
                                     f"intent:{t.target}@group_norm_backward_partials",
                                     f"intent:{t.target}@shared-inner-reductions")
        w = load_workload(t.workload)
        assert w.default_baseline == t.baseline == "triton"
        assert all(label in w.implementations for label in t.implementations)
        plain, manual, shared = [w.implementations[n].prepare for n in t.implementations]
        assert [arm.keywords["fusion"] for arm in (plain, manual, shared)] == [False, False, True]
        assert plain.args == shared.args
        assert plain.args[2].author != manual.args[2].author


def test_grouped_authors_keep_the_historical_source_and_flashinfer_protocols():
    from intentbench.loading import load_workload
    from intentbench.studies.revision import grouped_decompositions
    from intentbench.workloads.flashinfer import COMPARISONS
    from intentbench.workloads.submitted import GROUPED_FORWARD, OPERATORS

    historical = [t for t in trials() if t.name in GROUPED_FORWARD and t.family == "gpu"]
    assert len(historical) == 8
    table = [t for t in trials() if t.name in GROUPED_FORWARD and t.family == "table5"]
    assert len(table) == 4
    for t in table:
        spec = COMPARISONS[t.tier]
        assert spec.spec == OPERATORS["cutile"]["dense_attention_forward"]
        assert spec.backend == ("fa3" if t.device_model == "H100" else "fa2")
        assert t.baseline == "flashinfer" and t.seed == 0
    pairs = list(grouped_decompositions())
    assert len(pairs) == 4
    for pair in pairs:
        matched = [t for t in historical if t.name == pair.name and t.target == pair.target]
        assert len(matched) == 2 and not pair.records
        w = load_workload(pair.workload)
        for t in matched:
            ordinary = load_workload(t.workload)
            assert pair.case == t.case and pair.measurement == t.measurement
            assert pair.seed == t.seed == 0 and pair.baseline == t.baseline == "cutile"
            assert w.inputs.args == ordinary.inputs.args and w.oracle.args == ordinary.oracle.args
            assert w.implementations["cutile"].prepare.args == ordinary.implementations["cutile"].prepare.args
            assert w.tolerance == ordinary.tolerance and (w.tolerance.atol, w.tolerance.rtol) == (.05, .02)
            assert set(ordinary.implementations) == {"intent:triton", "intent:cutile", "cutile"}
        spec = OPERATORS["cutile"][pair.name]
        assert spec.symbol == "attention" and spec.author == "online_grouped_causal"
        batch, dtype = (4, "float16") if pair.name == "official_fmha" else (2, "bfloat16")
        assert spec.dtype == dtype and spec.shape == (batch, 32, 8, 4096, 128)
        arms = [w.implementations[p].prepare.args[0].author for p in pair.implementations]
        assert arms == [spec.symbol, spec.author]


@pytest.mark.parametrize("name,online", [
    ("mla_prefill", "online_latent_prefill"),
    ("absorbed_mla_decode", "online_latent_decode"),
    ("splitk_mla_decode", "online_splitk_mla_decode"),
    ("gemma_decode", "windowed_gemma_decode"),
    ("sliding_window_attention", "online_window_attention"),
    ("attention_sink_prefill", "online_sink_prefill"),
])
def test_attention_decomposition_has_one_unchanged_reference_for_both_authors(name, online):
    from intentbench.loading import load_workload
    from intentbench.studies.revision import latent_decompositions, window_decompositions, sink_decompositions
    from intentbench.workloads.submitted import OPERATORS

    original = [t for t in trials() if t.family == "gpu" and t.name == name]
    selected = (*latent_decompositions(), *window_decompositions(), *sink_decompositions())
    pairs = [t for t in selected if t.name == name]
    assert len(original) == 4 and len(pairs) == 2
    spec = OPERATORS["cutile"][name]
    assert spec.author == online and spec.symbol == name
    for pair in pairs:
        assert not pair.records
        work = load_workload(pair.workload)
        for trial in (t for t in original if t.target == pair.target):
            current = load_workload(trial.workload)
            assert pair.case == trial.case and pair.measurement == trial.measurement
            assert pair.seed == trial.seed == 0 and pair.baseline == trial.baseline == "cutile"
            assert work.inputs.args == current.inputs.args and work.oracle.args == current.oracle.args
            assert work.tolerance == current.tolerance
            assert work.implementations["cutile"].prepare.args == current.implementations["cutile"].prepare.args
        assert [work.implementations[label].prepare.args[0].author for label in pair.implementations] == [
            spec.symbol, online
        ]


def test_seeded_product_compares_author_rounding_boundaries_without_rebinding_history():
    from intentbench.loading import load_workload
    from intentbench.studies.revision import seeded_decompositions

    pairs = list(seeded_decompositions())
    assert {p.target for p in pairs} == {"triton", "cutile"} and len(pairs) == 2
    for p in pairs:
        assert not p.records and p.baseline == "triton"
        work = load_workload(p.workload)
        original = [x for x in trials() if x.name == p.name and x.target == p.target]
        assert {x.device_model for x in original} == {"H100", "RTX 5090D"}
        for t in original:
            ordinary = load_workload(t.workload)
            assert (t.measurement, t.case, t.seed) == (p.measurement, p.case, p.seed)
            assert work.inputs.args == ordinary.inputs.args
            assert work.oracle.args == ordinary.oracle.args
            assert work.tolerance == ordinary.tolerance
            assert work.implementations[t.baseline].prepare.args == ordinary.implementations[t.baseline].prepare.args
            old = ordinary.implementations[f"intent:{p.target}"].prepare.args[0]
            assert old.symbol == "mamba_chunk_scan" and not old.author
        assert [work.implementations[a].prepare.args[0].author for a in p.implementations] == [
            "mamba_chunk_scan", "seeded_chunk_scan"]


@pytest.mark.parametrize("name,fold", [
    ("absorbed_mla_decode", "online_latent_decode"),
    ("splitk_mla_decode", "online_splitk_mla_decode"),
    ("paged_mla_decode", "paged_latent_fold"),
    ("paged_mla_decode_partials", "paged_latent_split"),
    ("block_sparse_gqa_decode", "online_block_sparse_gqa_decode"),
    ("gemma_decode", "windowed_gemma_decode"),
    ("mla_prefill", "online_latent_prefill"),
])
def test_host_pair_uses_the_submitted_fold_and_keeps_the_dense_author(name, fold):
    from intentbench.loading import load_workload
    from intentbench.studies.historical import trials
    from intentbench.studies.revision import host_forward_decompositions
    from intentbench.workloads.submitted import OPERATORS

    pair, = [p for p in host_forward_decompositions() if p.name == name]
    original, = [t for t in trials() if t.target == "mojo" and t.name == pair.name]
    assert not pair.records and pair.measurement == original.measurement
    assert (pair.seed, pair.case, pair.baseline) == (original.seed, original.case, "torch")
    work, source = load_workload(pair.workload), load_workload(original.workload)
    spec = OPERATORS["mojo"][pair.name]
    assert spec.author == fold
    assert work.inputs.args == source.inputs.args and work.oracle.args == source.oracle.args
    assert work.tolerance == source.tolerance
    assert work.implementations["torch"].prepare.args == source.implementations["torch"].prepare.args
    assert [work.implementations[label].prepare.args[0].author for label in pair.implementations] == [
        spec.symbol, spec.author
    ]


def test_routing_and_window_comparisons_retain_the_registered_sources():
    from pathlib import Path
    from intentbench.loading import load_workload
    from intentbench.references.cuda_corpus import adapter
    import intentbench

    keys = ("moe_expert_projection", "moe_splitk_expert_projection", "grouped_flash_decode",
            "dropout", "sliding_window_attention")
    entries = [t for t in trials() if t.family == "gpu" and t.name in keys]
    assert len(entries) == 6 * 2 * 2
    for t in entries:
        w = load_workload(t.workload)
        assert t.baseline == t.tier == w.default_baseline
        assert (Path(intentbench.__file__).parent / adapter(t.tier, t.name)).is_file()
        assert (t.measurement["method"] == "cuda_graph") == (t.name == "dropout")
        assert "intent:" + t.target in w.implementations


def test_round_trip_routes_and_causal_window_boundaries():
    torch = pytest.importorskip("torch")
    from intentbench.workloads.submitted import OPERATORS, oracle
    op = OPERATORS["cutile"]
    x = torch.tensor([[1.], [2.]])
    membership = torch.tensor([1, 3, 0, 2], dtype=torch.int32)
    weight = torch.tensor([[[3.]], [[7.]]])
    result = oracle(op["moe_expert_projection"], None,
                    (x, torch.tensor([0, 2, 4]), membership, weight))
    assert result.reshape(-1).tolist() == [7., 3., 14., 6.]
    k = torch.zeros(1, 1, 4, 1)
    q = torch.zeros(1, 2, 4, 1)
    v = torch.arange(4.).reshape_as(k)
    result = oracle(op["sliding_window_attention"], None, (q, k, v, 1., 2))
    assert result.flatten().tolist() == [0., .5, 1.5, 2.5] * 2
    result = oracle(op["grouped_flash_decode"], None, (q[:, :, :1], k, v, 1.))
    assert result.flatten().tolist() == [1.5, 1.5]


def test_study_plan_and_run_filter_the_same_device():
    from intentbench.studies.product import trials as products
    args = SimpleNamespace(suite="product", plan=True, model=None, target=None,
                           family=None, select=None, tier=None, case=None,
                           variants=False, param=None, baseline=None)
    env = SimpleNamespace(device="cuda:0")
    planned = list(selection(args, products(), env, ()))
    assert {p.target for p in planned} == {"triton", "cutile"}
    args.plan = False
    assert planned == list(selection(args, products(), env, ()))
    args.model = "H100"
    with pytest.raises(ValueError, match="historical"):
        list(selection(args, products(), env, ()))


def test_row_oracles_distinguish_abi_from_ideal_precision():
    for name in ("softmax_row", "rms_norm", "q8_k_quantize", "q4_k_dequantize", "q4_k_decode", "q4_k_prefill"):
        w = build(name)
        case = w.cases[0]
        x = np.linspace(-1., 1., 512, dtype=np.float32).reshape(2, 256)
        records = np.zeros((3, 1, 144), dtype=np.uint8)
        records[..., :2] = np.array([.125], dtype=np.float16).view(np.uint8)
        records[..., 4:8] = 1
        records[..., 16:] = 22
        if name == "q4_k_dequantize":
            args = (records,)
        elif name in ("q4_k_decode", "q4_k_prefill"):
            args = (records, x[:, None, :])
        else:
            args = (x,)
        ordinary = w.oracle(case, args)
        precise = w.fp64_oracle(case, args)
        leaves = lambda v: v if isinstance(v, tuple) else (v,)
        assert len(leaves(ordinary)) == len(leaves(precise))
        for storage, exact in zip(leaves(ordinary), leaves(precise)):
            if name == "q8_k_quantize":
                assert storage.dtype == exact.dtype == np.uint8
            else:
                assert storage.dtype == np.float32 and exact.dtype == np.float64
            np.testing.assert_array_equal(storage, exact.astype(storage.dtype))


def test_equal_magnitudes_select_the_declared_signed_endpoint():
    from intentbench.references.quantization import q8_records

    blocks = np.zeros((3, 256), "f")
    blocks[0, :2] = [127., -127.]
    blocks[1, :2] = [-127., 127.]
    first = q8_records(blocks)
    negative = q8_records(blocks, tie_break="negative")
    assert not np.array_equal(first[0], negative[0])
    np.testing.assert_array_equal(first[1:], negative[1:])
    np.testing.assert_array_equal(negative[:, :4].copy().view("<f4")[:, 0], [1., 1., 0.])
    np.testing.assert_array_equal(negative[0, 4:6].view("i1"), [127, -127])
    np.testing.assert_array_equal(negative, build("q8_k_quantize").oracle(None, (blocks,)))


def test_x86_historical_measurement_boundaries():
    from intentbench.model import Environment, Measurement
    native, switches = [], []
    for trial in trials():
        if trial.target != "mojo" or trial.device_model != "x86":
            continue
        args = SimpleNamespace(timeout=600, seed=0, check_reference=True)
        req = trial.request(args, Environment(threads=8), Measurement())
        assert req.environment.options["historical_cpu_wait"]
        measure = req.measurement
        if trial.tier == "native":
            native.append(trial.name)
            assert (measure.protocol, measure.method, measure.paired_rounds,
                    measure.samples, measure.warmup) == ("mojo_native", "native", 2, 7, 0)
        if trial.family == "passes":
            switches.append(trial.name)
            assert (measure.protocol, measure.scope, measure.cache) == ("host_eager", "host_call", "warm")
            if trial.name == "shared-input":
                assert req.environment.options["public_entry"]
    assert len(native) == 7
    assert set(switches) == {"welford", "prune", "joint", "shared-input", "input-reuse"}

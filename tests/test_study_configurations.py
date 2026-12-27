"""Ablations execute through the regular workload boundary."""
from dataclasses import replace
from types import SimpleNamespace

import pytest


def test_grouped_panel_interventions_change_different_work_and_reject_collapsed_arms():
    from intentbench.studies.mechanisms import grouped_panel_factorial, grouped_panel_work
    from intentbench.studies.historical import trials
    from intentbench.workloads.segment_folds import GROUPED_CASE

    original, = [t for t in trials() if t.target == "mojo" and t.name == "input-reuse"]
    assert original.case == GROUPED_CASE and original.measurement["protocol"] == "host_eager"
    for t, k in zip(grouped_panel_factorial(), (2048, 4096, 8192), strict=True):
        assert f"-K{k}-" in t.case and t.measurement["protocol"] == "mojo_native"
        rows = []
        for label, cfg in t.configurations.items():
            opts = cfg["exits"]["mojo"]["options"]
            choice, = cfg["nodes"]["cpu"]["decisions"].values()
            query = 16 if choice["candidate"] == "grain-256" else 64
            products = [(96, 3), (32, 2)] if opts["wide_register_panels"] else [(128, 2)]
            sweep = dict(owners=1024, members=k, query_rows=query, key_depth=128, value_width=128,
                         key_bits=16, value_bits=16, panel_width=128,
                         register_products=[[query, n, 128, 8, p, 16] for n, p in products] * 2)
            rows.append(dict(implementation=label, metadata=dict(
                author_program="grouped_attention", selection=dict(member_sweeps=[sweep]))))
        a, b, c, d = grouped_panel_work(t, rows)
        assert a["input_bytes"] == b["input_bytes"] == 4*c["input_bytes"] == 4*d["input_bytes"]
        assert a["input_bytes"] == 64 * k * 128 * 2 * 2
        assert a["vector_fmas"] == b["vector_fmas"] == c["vector_fmas"] == d["vector_fmas"]
        assert a["register_tiles"] == c["register_tiles"] > b["register_tiles"] == d["register_tiles"]
        rows[-1]["metadata"] = rows[-2]["metadata"]
        with pytest.raises(ValueError, match="register products"):
            grouped_panel_work(t, rows)
        rows[-1]["metadata"] = rows[1]["metadata"]
        with pytest.raises(ValueError, match="input preparation"):
            grouped_panel_work(t, rows)


def test_matrix_issues_count_the_live_tail_and_reject_an_extra_or_missing_body():
    from intentbench.implementations.program import matrix_issue_sites
    from intentbench.studies.mechanisms import matrix_issue_factorial, matrix_issue_work

    for trial in matrix_issue_factorial():
        rows = []
        k = int(trial.tier[1:])
        for label, config in trial.configurations.items():
            opts = config["exits"]["bangc"]["options"]
            height = 128 if opts["split_matrix_rows"] else 256
            lines = ["__sync_cluster();"]
            if opts["matrix_lookahead"]:
                lines.append("__memcpy_async(dst, src, 512, GDRAM2NRAM);")
            for depth in (k, 4096 % k):
                if depth:
                    lines.append("__MLU_WRAM_SIZE__")
                    dims = f", {depth}, {height}, 1, 1, 1, 1, 1, 256);"
                    lines.extend([f"if (add) __bang_conv_partial(c, a, b, c{dims} "
                                  f"else __bang_conv(c, a, b{dims}"] * (256 // height))
            code = matrix_issue_sites(dict(source="\n".join(lines), rows=[dict(tasks=16, bytes=753664)],
                                           grid=[224, 1, 1]))
            plan = {key: item["candidate"] for stage in config["nodes"].values()
                    for key, item in stage["decisions"].items()}
            rows.append(dict(implementation=label, metadata=dict(author_program="gemm", selection=dict(
                matrix_issues=code, runtime_identity=dict(structures=plan)))))
        a, b, c, d = matrix_issue_work(trial, rows)
        assert a["matrix_issues"] == c["matrix_issues"] == b["matrix_issues"] * 2
        assert d["panel_products"] == (28672 if k == 128 else 19712)
        assert a["tail_depth"] == 4096 % k
        assert len({arm["activation_bytes"] for arm in (a, b, c, d)}) == 1
        issued = rows[-1]["metadata"]["selection"]["matrix_issues"]
        issued["async_inputs"] = 0
        with pytest.raises(ValueError, match="transfer intervention"):
            matrix_issue_work(trial, rows)
        issued["async_inputs"] = 1
        issued["issues"].pop()
        with pytest.raises(ValueError, match="instruction geometry"):
            matrix_issue_work(trial, rows)


def test_training_pair_explicitly_binds_the_four_warp_summary_in_both_arms():
    from intentbench.studies.mechanisms import training_pair

    trial = training_pair("cutile", "H100", ("off", "on"))
    for cfg in trial.configurations.values():
        assert cfg["native"] == {"num_ctas": 1, "occupancy": 1, "num_worker_warps": 4}


def test_triton_shared_input_keeps_the_submitted_transfer_and_launch_in_both_arms():
    from intentbench.studies.historical import trials

    trial, = [t for t in trials() if t.target == "triton" and t.family == "passes"
              and t.name == "shared-input" and t.device_model == "H100"]
    assert trial.baseline == "intent:triton@off"
    expected = {"levels/execution/block::contraction": {"candidate": "64x32x32"}}
    for arm in ("off", "on"):
        cfg = trial.configurations["intent:triton@" + arm]
        assert cfg["exits"]["triton"]["options"] == {"matrix_descriptors": False}
        assert cfg["native"] == {"num_warps": 4, "num_stages": 2}
        assert cfg["nodes"]["block"] == {
            "decisions": expected,
            "optimizations": {"levels/execution/block::shared-input": arm == "on"},
        }


def test_warp_panel_factorial_fixes_the_surrounding_program_and_launch():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import warp_panels

    pairs = list(warp_panels())
    assert len(pairs) == 2
    for row in pairs:
        ref, = [t for t in trials() if t.device_model == "RTX 5090D" and t.target == row.target
                and t.workload == row.workload and t.family == "gpu" and t.case == row.case]
        assert (row.seed, row.measurement, row.baseline) == (ref.seed, ref.measurement, ref.baseline)
        arms = list(row.configurations.values())
        assert len(arms) == 4
        assert all(c["native"] == {"num_warps": 8, "num_stages": 3} and
                   c["nodes"]["block"]["decisions"] == arms[0]["nodes"]["block"]["decisions"]
                   for c in arms)
        for cfg in arms:
            transfers = cfg["nodes"]["block"]["optimizations"]["levels/execution/block::segment-transfers"]
            assert transfers == cfg["exits"]["triton"]["options"]["host_descriptors"]
        opts = [c["exits"]["triton"]["options"] for c in arms]
        assert {(o["host_descriptors"], o["split_warp_products"]) for o in opts} == {
            (False, False), (False, True), (True, False), (True, True)
        }


def test_chunk_application_is_an_explicit_gpu_author_choice(monkeypatch):
    from intentbench.studies.revision import application_precision, decompositions
    from intentbench.workloads import decomposition as module

    rows = list(application_precision())
    assert {(r.target, r.tier) for r in rows} == {
        (t, tier) for t in ("triton", "cutile") for tier in ("large", "tail")
    }
    old = [r for r in decompositions() if r.name == "gated_delta"]
    assert len(old) == len(module.TARGETS) * len(module.LENGTHS)
    assert all(r.implementations == module.participants(r.target) for r in old)
    assert all(r.baseline == module.application_pair(r.target)[0] and
               r.check_only == (r.tier == "tail") for r in rows)
    with pytest.raises(ValueError, match="CUDA"):
        module.application_pair("mojo")
    author = object()
    monkeypatch.setattr(module, "load_intent_examples", lambda _: SimpleNamespace(chunk_gated_delta=author))
    monkeypatch.setattr(module, "resolve_backend_device", lambda *a, **kw: "cuda")
    monkeypatch.setattr(module, "transfer_tensors", lambda args, _: args)
    monkeypatch.setattr(module, "bind_definition", lambda definition, target, args, *rest, **kw:
                        (definition, args, kw))
    data = tuple(range(6))
    assert {(narrow, first) for _, narrow, first in module.APPLICATION_ARMS} == {
        (False, False), (True, False), (False, True), (True, True)
    }
    for _, flag, first in module.APPLICATION_ARMS:
        definition, args, meta = module.prepare_application("triton", flag, first, None, data, None)
        assert definition is author and args == (*data, 64, flag, first)
        assert meta["author_program"] == "chunk_gated_delta"
        assert meta["extra_metadata"]["author_options"]["bf16_application"] == flag
        assert meta["extra_metadata"]["author_options"]["beta_first"] == first

from intentbench.model import Environment, Implementation, Measurement, PreparedCall
from intentbench.request import RunRequest
from intentbench.service import resolve_workload
from intentbench.studies.interventions import configure
from intentbench.studies.revision import record_products
from intentbench.studies.mechanisms import projection_factorial


def request(trial):
    args = SimpleNamespace(seed=11, timeout=300)
    return trial.request(args, Environment(), Measurement())


def test_interval_author_pairs_preserve_the_historical_reference_and_clock():
    from intentbench.studies.historical import trials
    from intentbench.studies.revision import decompositions
    from intentbench.workloads import submitted

    original = {t.name: t for t in trials() if t.target == "mojo" and t.name in submitted.INTERVAL_AUTHORS}
    pairs = [t for t in decompositions() if t.name in original]
    assert len(original) == len(pairs) == 3
    for pair in pairs:
        source = original[pair.name]
        assert source.baseline == "torch" and source.case != pair.case
        assert (pair.seed, pair.measurement) == (source.seed, source.measurement)
        assert pair.baseline == pair.implementations[0] == "intent:mojo@dense"
        spec = submitted.OPERATORS["mojo"][pair.name]
        assert spec.symbol == pair.name and spec.author == submitted.INTERVAL_AUTHORS[pair.name][0]
        assert pair.case == submitted.interval_pair(pair.name).cases[0].name


def test_int8_tail_adapter_is_explicit_and_only_for_cuda_correctness():
    from intentbench.studies.product import trials

    tasks = [t for t in trials() if t.name == "int8_gemm"]
    tail, = (t for t in tasks if t.target == "triton" and t.tier == "tail")
    assert tail.check_only and tail.baseline == "aten:padded_int_mm"
    assert tail.parameters == {"m": 127, "k": 257, "n": 193}
    assert all(t.baseline == ("torch" if t.target == "triton" else "aten:cpu")
               for t in tasks if t is not tail)
    assert request(tail).baseline is None
    args = SimpleNamespace(seed=0, timeout=600, check_reference=True)
    req = tail.request(args, Environment(device="cuda:0"), Measurement())
    assert not req.measurement.enabled
    assert req.implementations == ("intent:triton", "aten:padded_int_mm")
    work = resolve_workload(req)
    assert {"torch", "aten:padded_int_mm"} <= set(work.implementations)
    assert work.oracle is not None


@pytest.mark.parametrize("m,k,n", [(127, 257, 193), (1, 3, 7), (32, 16, 8)])
def test_padded_int_mm_rebuilds_both_operands_each_launch(m, k, n):
    torch = pytest.importorskip("torch")
    from intentbench.references.author_irregular import prepare

    rng = torch.Generator().manual_seed(421)
    a = torch.randint(-32, 32, (m, k), generator=rng, dtype=torch.int8)
    b = torch.randint(-32, 32, (k, n), generator=rng, dtype=torch.int8)
    bias = torch.arange(n, dtype=torch.int32)
    call = prepare("int8_gemm", "aten:padded_int_mm", (a, b, bias), None)
    for _ in range(2):
        call.launch()
        actual = call.result()
        assert actual.shape == (m, n) and actual.dtype == torch.int32
        torch.testing.assert_close(actual, a.int() @ b.int() + bias, atol=0, rtol=0)
        a[:1].fill_(127)
        b[:, -1].fill_(-128)
        bias.add_(1)


def test_product_references_match_the_registered_device_comparisons():
    from intentbench.studies.product import trials

    expected = {
        **{(name, target): "ggml" for name in ("q4_projection", "weighted_rms_norm")
           for target in ("mojo", "rvv")},
        ("gated_delta", "mojo"): "ggml",
        ("histogram", "cutile"): "cub",
        ("histogram", "bangc"): "aten:source",
    }
    found = set()
    for t in trials():
        key = t.name, t.target
        if key not in expected:
            continue
        found.add(key)
        assert t.baseline == expected[key]
        if not t.check_only:
            req = request(t)
            assert req.baseline in resolve_workload(req).implementations
    assert found == set(expected)


def test_matrix_pair_fixes_per_core_tile_and_shared_rhs_across_local_prefetch():
    from intentbench.studies.mechanisms import matrix_pair
    from intentbench.studies.historical import trials

    historical = next(t for t in trials() if t.name == "matrix-pipeline" and t.target == "bangc")
    assert historical.configurations == matrix_pair(192).configurations
    assert historical.records == ("passes/23/bangc", "passes/24/bangc")
    for depth in (128, 192):
        a, b = matrix_pair(depth).configurations.values()
        assert a["nodes"] == b["nodes"]
        assert a["nodes"]["block"]["decisions"]["levels/execution/block::contraction"] == {
            "candidate": f"256x256x{depth}"}
        assert a["nodes"]["dsa"]["decisions"]["levels/storage/dsa::panel-supply"] == {
            "candidate": "shared-rhs-16"}
        assert [c["exits"]["bangc"]["options"] for c in (a, b)] == [
            {"matrix_lookahead": False}, {"matrix_lookahead": True}]


def test_record_factorial_preserves_workload_and_historical_clock():
    from intentbench.studies.mechanisms import record_factorial
    from intentbench.studies.historical import trials

    originals = {t.name: t for t in trials() if t.target == "mojo"}
    entries = list(record_factorial())
    assert len({t.path for t in entries}) == 4
    for t in entries:
        original = originals[t.name]
        assert (t.seed, t.case, t.workload) == (original.seed, original.case, original.workload)
        assert t.measurement == dict(original.measurement, paired_rounds=4)
        req = request(t)
        assert set(req.implementations) <= resolve_workload(req).implementations.keys()
        assert [(c["nodes"]["cpu"]["optimizations"]["levels/execution/cpu::member-vectors"],
                 c["exits"]["mojo"]["options"]["partial_records"])
                for c in req.configurations.values()] == [
                    (False, False), (False, True), (True, False), (True, True)]


def test_pointwise_overlap_crosses_the_map_and_retains_the_external_baseline():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import pointwise_factorial

    original = next(t for t in trials() if t.target == "bangc" and t.name == "relu")
    t = pointwise_factorial()
    assert (t.seed, t.case, t.workload, t.baseline) == (
        original.seed, original.case, original.workload, "cnnl")
    assert t.measurement == dict(original.measurement, paired_rounds=4)
    req = request(t)
    assert set(req.implementations) == set(t.configurations) | {"cnnl"}
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    assert [(c["exits"]["bangc"]["options"]["pointwise_lookahead"],
             c["exits"]["bangc"]["optimizations"]["exits/bangc::local-intrinsics"])
            for c in t.configurations.values()] == [
                (False, False), (False, True), (True, False), (True, True)]


def test_gather_changes_only_offset_width_and_member_tail_policy():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import crossed_arms, indexed_gather_factorial

    trial = indexed_gather_factorial()
    original = next(t for t in trials() if t.name == trial.name and t.target == trial.target)
    assert (trial.workload, trial.case, trial.seed) == (
        original.workload, original.case, original.seed)
    assert trial.measurement == dict(original.measurement, paired_rounds=4)
    req = request(trial)
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    assert crossed_arms(trial) == list(req.configurations)
    assert trial.baseline == next(iter(req.configurations))
    for cfg in req.configurations.values():
        assert cfg["nodes"]["cpu"]["decisions"] == {
            "levels/execution/cpu::ordered-owners": {"candidate": "grain-256"}}
    assert [cfg["exits"]["mojo"]["options"] for cfg in req.configurations.values()] == [
        {"peel_indexed_tails": peel, "dword_gather": narrow}
        for peel in (False, True) for narrow in (False, True)]


def test_packed_record_factorials_preserve_the_complete_product_inputs():
    from intentbench.studies.mechanisms import packed_record_factorials, crossed_arms
    from intentbench.studies.product import trials

    product = {t.tier: t for t in trials() if t.name == "q4_projection" and t.target == "mojo"}
    controls = list(packed_record_factorials())
    assert {t.tier for t in controls} == {"record-small", "record-medium", "record-large"}
    for t in controls:
        src = product[t.tier.removeprefix("record-")]
        assert (t.workload, t.case, t.seed, t.parameters) == (
            src.workload, src.case, src.seed, src.parameters)
        assert src.baseline == "ggml" and product["tail"].check_only
        assert t.measurement["paired_rounds"] == 4
        assert t.baseline == crossed_arms(t)[0]
        req = request(t)
        assert set(req.implementations) <= resolve_workload(req).implementations.keys()
        assert [c["exits"]["mojo"]["options"] for c in req.configurations.values()] == [
            {"record_group": width, "record_vnni": True, "record_pairs": flag}
            for width in (1, 4) for flag in (False, True)
        ]


def test_printed_plan_preserves_the_factorial_order(capsys):
    import json
    from intentbench.cli import main
    from intentbench.studies.mechanisms import indexed_chain_factorial, crossed_arms

    t = indexed_chain_factorial()
    assert main(["run", "--suite", "revision", "--plan", "--target", t.target,
                 "--family", t.family, "--select", t.name, "--tier", t.tier]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert list(printed["configurations"]) == crossed_arms(t)
    assert list(printed["configurations"])[0] == t.baseline


def test_indexed_chain_preserves_routing_initial_state_and_measurement():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import indexed_chain_factorial

    trial = indexed_chain_factorial()
    original = next(t for t in trials() if t.name == trial.name and t.target == trial.target)
    assert (trial.workload, trial.case, trial.seed) == (
        original.workload, original.case, original.seed)
    assert trial.measurement == dict(original.measurement, paired_rounds=4)
    req = request(trial)
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    assert [cfg["exits"]["mojo"]["options"] for cfg in req.configurations.values()] == [
        {"pack_projections": packed, "panel_brgemm": library,
         **({} if library else {"panel_register_shape": [8, 2]})}
        for packed in (False, True) for library in (False, True)
    ]


def test_projection_experiment_holds_the_decode_and_publication_fixed():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import projection_packing_factorials

    all_rows = list(projection_packing_factorials())
    assert sorted(t.name for t in all_rows) == [
        "mla_head_query_projection", "mla_head_value_projection", "quantized_gemm", "w4a8_gemm"]
    for t in all_rows:
        original, = [x for x in trials() if x.name == t.name and x.target == t.target]
        assert not t.records and (t.workload, t.case, t.seed) == (
            original.workload, original.case, original.seed)
        assert t.measurement == dict(original.measurement, paired_rounds=4)
        req = request(t)
        assert set(req.implementations) <= resolve_workload(req).implementations.keys()
        assert [v["exits"]["mojo"]["options"] for v in req.configurations.values()] == [
            {"reuse_projection_rhs": reuse, "panel_brgemm": native}
            for reuse in (False, True) for native in (False, True)]


def test_column_dot_holds_the_packed_input_and_historical_timing_fixed():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import column_dot_factorial, crossed_arms

    t = column_dot_factorial()
    ref = next(r for r in trials() if r.name == t.name and r.target == "mojo")
    assert (t.workload, t.case, t.seed) == (ref.workload, ref.case, ref.seed)
    assert t.measurement == dict(ref.measurement, paired_rounds=4)
    assert t.baseline == "intent:mojo@stream-widened"
    req = request(t)
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    cells = [t.configurations[k] for k in crossed_arms(t)]
    assert {c["nodes"]["cpu"]["decisions"]["levels/execution/cpu::ordered-owners"]["candidate"]
            for c in cells} == {"shared-256x4"}
    assert [(c["exits"]["mojo"]["options"]["block_packed_columns"],
             c["exits"]["mojo"]["options"]["bf16_reduction_pairs"]) for c in cells] == [
        (False, False), (False, True), (True, False), (True, True),
    ]


def test_decoded_panel_interventions_preserve_the_program_and_column_trial():
    from intentbench.studies.mechanisms import column_dot_factorial, decoded_panel_factorial, crossed_arms

    original, t = column_dot_factorial(), decoded_panel_factorial()
    assert t.tier == "decoded-panel" and original.tier == "column-dot"
    assert (t.workload, t.case, t.seed, t.measurement) == (
        original.workload, original.case, original.seed, original.measurement)
    assert t.baseline == "intent:mojo@repeat-vector"
    req = request(t)
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    cells = [t.configurations[k] for k in crossed_arms(t)]
    assert all(cell["nodes"] == original.configurations[original.baseline]["nodes"] for cell in cells)
    opts = [cell["exits"]["mojo"]["options"] for cell in cells]
    assert all(opt["decoded_panels"] for opt in opts)
    assert [(opt["reuse_decoded_columns"], opt["decoded_brgemm"]) for opt in opts] == [
        (False, False), (False, True), (True, False), (True, True),
    ]


def test_private_panel_interventions_hold_packing_and_author_fixed():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import private_panel_factorial

    t = private_panel_factorial()
    ref = next(r for r in trials() if r.name == t.name and r.target == "mojo")
    assert (t.seed, t.case, t.workload) == (ref.seed, ref.case, ref.workload)
    assert t.measurement == dict(ref.measurement, paired_rounds=4)
    req = request(t)
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    assert [(cfg["nodes"]["cpu"]["decisions"]["levels/execution/cpu::ordered-owners"]["candidate"],
             cfg["exits"]["mojo"]["options"]["panel_brgemm"])
            for cfg in req.configurations.values()] == [
                ("grain-8", False), ("grain-8", True), ("grain-4", False), ("grain-4", True)]


def test_record_partials_keep_the_quartet_study_separate():
    from intentbench.studies.revision import partial_products

    original = list(record_products())
    additions = list(partial_products())
    assert len(original) == len(additions) == 8
    for t, ref in zip(additions, original, strict=True):
        assert t.name == ref.name + "-partials"
        assert t.options == (ref.options if t.check_only else {"record_product_work": True})
        assert replace(t, name=ref.name, configurations=ref.configurations,
                       baseline=ref.baseline, options=ref.options) == ref
        req = request(t)
        assert set(req.implementations) <= resolve_workload(req).implementations.keys()
        options = [cfg["exits"]["rvv"]["options"] for cfg in req.configurations.values()]
        assert options == [dict(record_group=g, record_tiles=on, record_partials=True)
                           for g in (1, 4) for on in (False, True)]


def test_vlen128_crosses_owner_geometry_and_local_implementation():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import vector_factorials

    originals = {t.name: t for t in trials() if t.target == "rvv" and t.tier == "weft"}
    tasks = list(vector_factorials())
    assert len({t.path for t in tasks}) == 3
    for t in tasks:
        old = originals[t.name]
        assert (t.seed, t.case, t.measurement) == (old.seed, old.case, old.measurement)
        assert not t.records
        req = request(t)
        assert set(req.implementations) <= resolve_workload(req).implementations.keys()
        packed = t.name == "q4_k_projection"
        outer = "record_group" if packed else "segment_width"
        local = "record_tiles" if packed else "panel_products"
        settings = [c["exits"]["rvv"]["options"] for c in t.configurations.values()]
        assert [(s[outer], s[local]) for s in settings] == [
            (w, enabled) for w in ((1, 4) if packed else (8, 16)) for enabled in (False, True)
        ]


def test_crossed_projection_changes_only_traversal_and_panel_strategy():
    trials = list(projection_factorial())
    assert len({t.path for t in trials}) == 8
    for trial in trials:
        req = request(trial)
        workload = resolve_workload(req)
        assert [c.name for c in workload.cases] == [trial.case]
        assert set(req.implementations) <= workload.implementations.keys()
        assert req.measurement.enabled == (trial.tier != "tail")
        if trial.target == "mojo":
            assert req.measurement.warmup is None and req.measurement.samples is None
            assert (req.measurement.warmup_ms, req.measurement.rep_ms) == (25., 100.)
        else:
            assert (req.measurement.cache, req.measurement.samples, req.measurement.warmup,
                    req.measurement.paired_rounds) == ("flush", 1, 0, 12)
        toggle = "register_products" if trial.target == "rvv" else "panel_brgemm"
        if trial.target == "mojo":
            assert trial.baseline == "intent:mojo@separate-inline"
            assert all(c["exits"]["mojo"]["options"]["pack_projections"]
                       for c in req.configurations.values())
        pairs = {(setting["nodes"]["cpu"]["optimizations"]["levels/execution/cpu::shared-input"],
                  setting["exits"][trial.target]["options"][toggle]) for setting in req.configurations.values()}
        assert pairs == {(False, False), (False, True), (True, False), (True, True)}


def test_native_operators_have_the_prescribed_dispatch_and_reference():
    from intentbench.studies.historical import trials
    from intentbench.workloads.native_cpu import OPERATORS
    entries = [t for t in trials() if t.family == "cpu" and t.tier == "native"]
    assert len(entries) == 7 and {t.name for t in entries} == set(OPERATORS)
    for trial in entries:
        assert trial.baseline == ("mojo" if trial.name.startswith("causal_") else "max")
        req = request(trial)
        assert req.measurement.scope == "operator" and req.measurement.method == "native"
        assert [c.name for c in resolve_workload(req).cases] == [trial.case]


def test_fixed_outer_and_local_effects_keep_round_pairing():
    from intentbench.studies.mechanisms import fold_comparisons, crossed_effects
    from intentbench.studies.revision import statistics

    trials = list(fold_comparisons(statistics()))
    assert len({t.path for t in trials}) == 4 * 3 * 3
    for t in trials:
        req = request(t)
        assert [c.name for c in resolve_workload(req).cases] == [t.case]
        if t.target == "mojo":
            assert list(t.configurations) == [
                "intent:mojo@projected", "intent:mojo@packets", "intent:mojo@panels"]
            assert t.baseline == "intent:mojo@projected"
            assert req.measurement.warmup is None and req.measurement.samples is None
            assert (req.measurement.warmup_ms, req.measurement.rep_ms) == (25., 100.)
            settings = [c["nodes"]["cpu"] for c in t.configurations.values()]
            assert all(c["decisions"] == settings[0]["decisions"] for c in settings)
            assert [c["optimizations"] for c in settings] == [
                {"levels/execution/cpu::interleave-columns": packets,
                 "levels/execution/cpu::segment-products": panels}
                for packets, panels in [(False, False), (True, False), (True, True)]]
            assert crossed_effects(t, []) is None
            continue
        assert len(t.configurations) == 4
        entries = list(t.configurations.values())
        assert entries[0]["nodes"] == entries[1]["nodes"] != entries[2]["nodes"] == entries[3]["nodes"]
        assert entries[0]["native"] == entries[2]["native"] != entries[1]["native"] == entries[3]["native"]
        rows = [dict(implementation=arm, correctness="passed", status="passed", speedup=8 / time,
                     metadata={"rounds": [dict(round=i, median_ms=time * (i + 1)) for i in range(4)]})
                for arm, time in zip(t.configurations, (8, 4, 4, 1), strict=True)]
        effects = crossed_effects(t, list(reversed(rows)))
        assert effects["outer_low"]["speedup"] == pytest.approx(2.)
        assert effects["outer_high"]["speedup"] == pytest.approx(4.)
        assert effects["interaction"]["speedup"] == pytest.approx(2.)
        rows[1]["metadata"]["rounds"].pop()
        assert crossed_effects(t, rows) is None


def test_segment_factorials_change_one_physical_choice_and_pruning():
    from intentbench.studies.mechanisms import BLOCK, segment_factorials
    from intentbench.studies.revision import statistics

    trials = tuple(segment_factorials(statistics()))
    assert len({t.path for t in trials}) == 3 * 3 * 2
    for t in trials:
        req = request(t)
        assert [c.name for c in resolve_workload(req).cases] == [t.case]
        assert req.measurement.paired_rounds == 4 and req.seed == 257
        configs = list(req.configurations.values())
        assert len(configs) == 4
        nodes = [c["nodes"]["block"] for c in configs]
        assert all(n["decisions"] == {
            BLOCK + "segment-partition": {"candidate": "128x128"}
        } for n in nodes)
        controls = [n["optimizations"] for n in nodes]
        variable = {k for k in controls[0] if len({c[k] for c in controls}) == 2}
        local = {"causal-pipeline": "segment-pipeline", "causal-transfer": "segment-transfers",
                 "causal-columns": "split-segment-product"}[t.name]
        assert variable == {BLOCK + "bound-segments", BLOCK + local}
        assert [(c[BLOCK + "bound-segments"], c[BLOCK + local]) for c in controls] == [
            (False, False), (False, True), (True, False), (True, True)]
        for c in configs:
            launch = c["native"]
            assert c["exits"][t.target]["options"]["parallel_panel_reads"] is False
            if t.target == "triton":
                pipeline = c["nodes"]["block"]["optimizations"][BLOCK + "segment-pipeline"]
                assert launch == {"num_warps": 8, "num_stages": 3 if pipeline else 1}
            else:
                assert launch == {"num_ctas": 1, "occupancy": 1, "num_worker_warps": 8}


def test_original_causal_case_pairs_native_choices_with_the_tutorial():
    from intentbench.studies.mechanisms import BLOCK, causal_native_choices

    req = request(causal_native_choices())
    assert req.baseline == "triton" and req.baseline in req.implementations
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    assert len(req.implementations) == 9 and req.seed == 0
    combinations = set()
    for config in req.configurations.values():
        flags = config["nodes"]["block"]["optimizations"]
        assert flags[BLOCK + "bound-segments"] and flags[BLOCK + "joint-moment"]
        assert config["native"]["num_warps"] == 8
        combinations.add((flags[BLOCK + "segment-transfers"], config["native"]["num_stages"],
                          flags[BLOCK + "split-segment-product"]))
    assert combinations == {(t, d, p) for t in (False, True) for d in (2, 3) for p in (False, True)}


def test_descriptor_placement_is_independent_of_traversal_and_timing():
    from intentbench.studies.mechanisms import BLOCK, causal_descriptors, causal_native_choices

    trial, reference = causal_descriptors(), causal_native_choices()
    req = request(trial)
    assert req.baseline == "triton" and req.implementations[-1] == "triton"
    assert len(req.implementations) == 5 and req.seed == 0
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    assert (trial.workload, trial.case, trial.measurement) == (
        reference.workload, reference.case, reference.measurement)
    arms = []
    for cfg in req.configurations.values():
        level = cfg["nodes"]["block"]
        flags = level["optimizations"]
        assert level["decisions"][BLOCK + "segment-partition"]["candidate"] == "128x128"
        assert flags[BLOCK + "segment-transfers"] and flags[BLOCK + "segment-pipeline"]
        assert flags[BLOCK + "joint-moment"] and not flags[BLOCK + "split-segment-product"]
        assert cfg["native"] == {"num_warps": 8, "num_stages": 3}
        assert not cfg["exits"]["triton"]["options"]["guard_empty_prefix"]
        arms.append((flags[BLOCK + "bound-segments"], cfg["exits"]["triton"]["options"]["host_descriptors"]))
    assert arms == [(False, False), (False, True), (True, False), (True, True)]


def test_zero_trip_branch_and_descriptor_scope_share_a_pruned_program():
    from intentbench.studies.mechanisms import BLOCK, causal_descriptors, causal_empty_prefix

    req = request(causal_empty_prefix())
    assert req.baseline == "triton" and req.implementations[-1] == "triton"
    assert len(req.implementations) == 5 and req.seed == 0
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    assert req.measurement == request(causal_descriptors()).measurement
    arms = []
    for cfg in req.configurations.values():
        assert cfg["nodes"]["block"]["optimizations"][BLOCK + "bound-segments"]
        assert cfg["native"] == {"num_warps": 8, "num_stages": 3}
        opts = cfg["exits"]["triton"]["options"]
        arms.append((opts["guard_empty_prefix"], opts["host_descriptors"]))
    assert arms == [(False, False), (False, True), (True, False), (True, True)]


def test_grouped_bounds_hold_the_native_cast_and_comparator_fixed():
    from intentbench.studies.mechanisms import BLOCK, grouped_encoding, grouped_bounds

    for old, new in zip(grouped_encoding(), grouped_bounds(), strict=True):
        req = request(new)
        assert new.measurement == old.measurement and new.case == old.case
        assert req.baseline == "triton" and len(req.implementations) == 5 and req.seed == 0
        assert set(req.implementations) <= resolve_workload(req).implementations.keys()
        controls = []
        for cfg in new.configurations.values():
            assert cfg["nodes"]["block"]["optimizations"][BLOCK + "native-e4m3-encoding"]
            owner = cfg["nodes"]["block"]["decisions"][BLOCK + "ordered-owners"]["candidate"]
            bounds = cfg["exits"][new.target]["options"]["bounded_e4m3"]
            controls.append((owner, bounds))
        assert controls == [(f"owners-{n}", use) for n in (8, 16) for use in (False, True)]


def test_grouped_workers_preserve_the_group_domain_and_external_clock():
    from intentbench.studies.mechanisms import BLOCK, grouped_bounds, grouped_workers

    for base, trial in zip(grouped_bounds(), grouped_workers(), strict=True):
        req = request(trial)
        assert trial.case == base.case and trial.measurement == base.measurement
        assert req.baseline == "triton" and len(req.implementations) == 5
        choices = []
        for cfg in trial.configurations.values():
            assert cfg["nodes"]["block"]["decisions"][BLOCK+"ordered-owners"]["candidate"] == "owners-16"
            options = cfg["exits"][trial.target]["options"]
            assert options["bounded_e4m3"]
            wide = options["wide_group_workers"]
            if trial.target == "triton":
                assert cfg["native"] == dict(num_warps=16 if wide else 8, num_stages=1)
            else:
                assert cfg["native"]["occupancy"] == 4
                assert cfg["native"].get("num_worker_warps") == (8 if wide else None)
            choices.append((wide, options["exact_constant_division"]))
        assert choices == [(w, d) for w in (False, True) for d in (False, True)]


def test_grouped_encoding_crosses_owner_count_and_conversion():
    from intentbench.studies.mechanisms import BLOCK, grouped_encoding, crossed_effects

    pairs = list(grouped_encoding())
    assert {t.target for t in pairs} == {"triton", "cutile"}
    for trial in pairs:
        req = request(trial)
        assert req.baseline == "triton" and req.baseline in req.implementations
        assert set(req.implementations) <= resolve_workload(req).implementations.keys()
        assert len(req.implementations) == 5 and req.seed == 0
        configs = tuple(req.configurations.values())
        assert all(c["native"] == configs[0]["native"] for c in configs)
        nodes = (c["nodes"]["block"] for c in configs)
        assert [(n["decisions"][BLOCK + "ordered-owners"]["candidate"],
                 n["optimizations"][BLOCK + "native-e4m3-encoding"]) for n in nodes] == [
            (f"owners-{rows}", active) for rows in (8, 16) for active in (False, True)]
        rows = [dict(implementation=arm, status="passed", correctness="passed", speedup=1.,
                     metadata={"rounds": [dict(round=i, median_ms=j + 1.) for i in range(4)]})
                for j, arm in enumerate(req.implementations)]
        effects = crossed_effects(trial, rows[::-1])
        assert effects["arms"] == list(trial.configurations)
        assert crossed_effects(trial, rows[:-1]) is None
        assert crossed_effects(trial, rows + [rows[0]]) is None
        rows[-1]["metadata"]["rounds"].pop()
        assert crossed_effects(trial, rows) is None


def test_study_preserves_author_and_oracle():
    trials = tuple(record_products())
    assert len({t.path for t in trials}) == len(trials) == 8
    for trial in trials:
        req = request(trial)
        restored = RunRequest.read(req.record())
        assert restored == req
        workload = resolve_workload(restored)
        assert len(workload.cases) == 1 and len(restored.implementations) == 3
        assert set(restored.implementations) <= set(workload.implementations)
        assert restored.measurement.enabled == (trial.tier != "tail")
        assert workload.cases[0].parameters["rows"] == (1 if trial.name.endswith("decode") else 128)
        assert req.measurement.paired_rounds == 12
        assert req.baseline == ("intent:rvv@grouped" if req.measurement.enabled else None)


def test_participants_are_independent_and_cannot_ignore_configuration():
    req = request(next(record_products()))
    base = resolve_workload(replace(req, configurations={}))
    seen = []
    values = object()

    def bind(case, inputs, env):
        assert inputs is values
        cfg = env.options["compiler"]["configuration"]
        seen.append(cfg)
        return PreparedCall(lambda: None, lambda: None, device="cpu",
                            metadata={"compiler_configuration": cfg})

    work = replace(base, implementations={"intent:rvv": Implementation("intent:rvv", bind)})
    variants = configure(work, req.configurations)
    for name in req.implementations:
        variants.implementations[name].prepare(work.cases[0], values, req.environment)
    assert seen == list(req.configurations.values()) and not req.environment.options
    assert list(work.implementations) == ["intent:rvv"]

    def ignore(*args):
        return PreparedCall(lambda: None, lambda: None, device="cpu")

    bare = replace(base, implementations={"intent:rvv": Implementation("intent:rvv", ignore)})
    with pytest.raises(ValueError, match="did not bind"):
        configure(bare, req.configurations).implementations[req.baseline].prepare(
            bare.cases[0], values, req.environment)


def test_quotient_axis_uses_the_original_noncausal_host_entry():
    from intentbench.studies.historical import trials

    pairs = [t for t in trials() if t.family == "passes"]
    assert len(pairs) == 22 and all(len(t.records) == 2 for t in pairs)
    trial, = (t for t in pairs if t.name == "input-reuse")
    req = request(trial)
    work = resolve_workload(req)
    assert len(work.cases) == 1 and req.measurement.scope == "host_call"
    off, on = req.configurations.values()
    assert off["exits"] == on["exits"] and req.seed == 0
    family = "levels/execution/cpu::ordered-owners"
    assert [s["nodes"]["cpu"]["decisions"][family]["candidate"] for s in (off,on)] == [
        "grain-256","shared-256x4-axis1"]


def test_source_mechanisms_hold_other_decisions_constant():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import BLOCK

    switches = [t for t in trials() if t.family == "passes" and t.target in ("triton", "cutile")
                and t.name in ("prune", "joint")]
    assert len(switches) == 4
    for trial in switches:
        req = request(trial)
        work = resolve_workload(req)
        assert len(work.cases) == 1 and len(req.implementations) == 2
        assert req.baseline == req.implementations[0] and req.measurement.paired_rounds
        left, right = req.configurations.values()
        assert left["native"] == right["native"]
        off, on = left["nodes"]["block"], right["nodes"]["block"]
        assert off["decisions"] == on["decisions"]
        flag = "bound-segments" if trial.name == "prune" else "joint-moment"
        if trial.name == "prune":
            assert on["optimizations"][BLOCK + "joint-moment"]
            if trial.target == "triton":
                assert left["native"] == {"num_warps": 8, "num_stages": 3}
        assert not off["optimizations"][BLOCK + flag]
        assert {**off["optimizations"], BLOCK + flag: True} == on["optimizations"]


def test_native_launch_requires_one_exact_schedule():
    from intentbench.implementations.program import native_launch

    rows = [{"id": 7, "native": {"num_warps": 4, "num_stages": 2}},
            {"id": 5, "native": {"num_warps": 4, "num_stages": 3}}]
    call = SimpleNamespace(artifact=SimpleNamespace(data={"rows": rows}), bind_row=lambda n: n)
    assert native_launch(call, {"num_warps": 4, "num_stages": 3}) == 5
    for choice in ({"num_warps": 4}, {"num_warps": 8}):
        with pytest.raises(ValueError, match="expected one"):
            native_launch(call, choice)


def test_native_schedule_must_match_each_program_member_before_binding():
    from intentbench.implementations.program import native_launch

    bound = []
    choices = [[{"id": 1, "native": {"occupancy": 2}}],
               [{"id": 7, "native": {"occupancy": 2}}]]
    call = SimpleNamespace(launch_rows=lambda: choices, bind_rows=bound.append)
    native_launch(call, {"occupancy": 2})
    assert bound == [(1, 7)]
    choices[1].append({"id": 3, "native": {"occupancy": 2}})
    with pytest.raises(ValueError, match="expected one"):
        native_launch(call, {"occupancy": 2})
    assert bound == [(1, 7)]


def test_hopper_pairs_fix_lookahead_and_the_native_launch():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import BLOCK, prefix_issue
    controls = list(prefix_issue())
    assert len(controls) == 2
    for t in controls:
        original, = [v for v in trials() if v.family == "table5" and v.tier == t.tier and v.target == t.target]
        assert t.target == "triton" and t.baseline == original.baseline == "flashinfer"
        assert (t.case, t.seed, t.workload, t.measurement) == (
            original.case, original.seed, original.workload, original.measurement)
        combinations = []
        for cfg in t.configurations.values():
            flags = cfg["nodes"]["block"]["optimizations"]
            assert flags[BLOCK + "segment-score-lookahead"] and flags[BLOCK + "segment-pipeline"]
            assert flags[BLOCK + "bound-segments"] and flags[BLOCK + "joint-moment"]
            assert not flags[BLOCK + "segment-outer-fast"]
            assert cfg["native"] == {"num_warps": 8, "num_stages": 2}
            options = cfg["exits"]["triton"]["options"]
            assert options["host_descriptors"] and options["guard_empty_prefix"]
            combinations.append((flags[BLOCK + "segment-longest-first"], options["paired_warpgroup"]))
        assert combinations == [(a, b) for a in (False, True) for b in (False, True)]


@pytest.mark.parametrize("lookahead", [False, True])
def test_prefix_order_separates_row_sweep_and_direction_on_fa3(lookahead):
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import BLOCK, prefix_order

    table = {(t.target, t.tier): t for t in trials() if t.family == "table5"}
    schedules = list(prefix_order(lookahead=lookahead))
    assert len(schedules) == 4 and len({t.path for t in schedules}) == 4
    for t in schedules:
        ref = table[t.target, t.tier]
        req = request(t)
        assert t.measurement == ref.measurement and t.case == ref.case
        assert t.workload == ref.workload and t.seed == ref.seed == 0
        assert t.baseline == ref.baseline == "flashinfer" and not t.records
        assert len(req.implementations) == 5
        assert set(req.implementations) <= resolve_workload(req).implementations.keys()
        permutations = []
        for cfg in t.configurations.values():
            opts = cfg["nodes"]["block"]["optimizations"]
            assert opts[BLOCK+"bound-segments"] and opts[BLOCK+"joint-moment"]
            assert all(BLOCK + name not in opts for name in (
                "segment-cache-order", "segment-cache-band", "segment-late-mass"))
            assert cfg["exits"] == {t.target: {"options": {"parallel_panel_reads": False}}}
            outer, ahead = opts[BLOCK+"segment-outer-fast"], opts[BLOCK+"segment-score-lookahead"]
            assert not (outer if lookahead else ahead)
            permutations.append((ahead if lookahead else outer, opts[BLOCK+"segment-longest-first"]))
        assert permutations == [(a, b) for a in (False, True) for b in (False, True)]


def test_cache_bounded_prefixes_keep_both_clocks_and_local_issues_distinct():
    from intentbench.studies.historical import trials
    from intentbench.studies.mechanisms import BLOCK, prefix_resources

    table = {(t.target, t.tier): t for t in trials() if t.family == "table5"}
    schedules = list(prefix_resources())
    assert len(schedules) == len({t.path for t in schedules}) == 4
    for t in schedules:
        ref = table[t.target, t.tier]
        assert (t.case, t.seed, t.measurement) == (ref.case, ref.seed, ref.measurement)
        assert (t.workload, t.baseline) == (ref.workload, ref.baseline)
        assert len(request(t).implementations) == 5 and not t.records
        combinations = []
        for cfg in t.configurations.values():
            flags = cfg["nodes"]["block"]["optimizations"]
            assert flags[BLOCK+"segment-cache-order"] == flags[BLOCK+"segment-cache-band"]
            assert not flags[BLOCK+"segment-outer-fast"]
            assert not flags[BLOCK+"segment-score-lookahead"]
            if t.target == "triton":
                active = flags[BLOCK+"segment-late-mass"]
            else:
                assert not flags[BLOCK+"segment-late-mass"]
                active = cfg["exits"][t.target]["options"]["fixed_segment_views"]
            combinations.append((flags[BLOCK+"segment-cache-order"], active))
        assert combinations == [(a, b) for a in (False, True) for b in (False, True)]


def test_checked_ranges_only_change_schedule_and_transfer_predication():
    from dataclasses import replace
    from intentbench.studies.mechanisms import checked_products, checked_ranges

    original, trial = checked_products(), checked_ranges()
    assert replace(trial, name=original.name, configurations=original.configurations) == original
    req = request(trial)
    assert len(req.implementations) == 5 and req.baseline == "cutile"
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    arms = []
    for cfg in req.configurations.values():
        assert cfg["native"] == {"num_ctas": 1, "num_worker_warps": 8, "occupancy": 1, "opt_level": 3}
        opts = cfg["exits"]["cutile"]["options"]
        assert opts["ordered_product_loads"] and opts["fixed_segment_views"]
        arms.append((opts["checked_prefix"], opts["checked_ranges"]))
    assert arms == [(False, False), (False, True), (True, False), (True, True)]


def test_checked_transfer_experiment_holds_the_moved_ranges_fixed():
    from dataclasses import replace
    from intentbench.studies.mechanisms import checked_ranges, checked_transfers

    base, trial = checked_ranges(), checked_transfers()
    assert replace(trial, name=base.name, configurations=base.configurations) == base
    req = request(trial)
    assert len(req.implementations) == 5 and set(req.implementations) <= resolve_workload(req).implementations.keys()
    seen = []
    for cfg in req.configurations.values():
        opts = cfg["exits"]["cutile"]["options"]
        controls = base.configurations["intent:cutile@" + ("split" if opts["checked_prefix"] else "masked") + "-ranges"]
        assert cfg["native"] == controls["native"]
        assert opts == {**controls["exits"]["cutile"]["options"],
                        "checked_loop_tma": opts["checked_loop_tma"]}
        seen.append((opts["checked_prefix"], opts["checked_loop_tma"]))
    assert seen == [(False, False), (False, True), (True, False), (True, True)]


def test_checked_product_uses_the_original_grouped_author_and_reference():
    from intentbench.studies.mechanisms import checked_products

    trial = checked_products()
    req = request(trial)
    assert req.workload == "program/attention" and trial.parameters == {"seq": 2048}
    assert len(req.implementations) == 5 and req.baseline == "cutile" and req.seed == 0
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    arms = []
    for cfg in req.configurations.values():
        assert cfg["native"] == {"num_ctas": 1, "num_worker_warps": 8, "occupancy": 1, "opt_level": 3}
        opts = cfg["exits"]["cutile"]["options"]
        assert opts["checked_ranges"] is False
        arms.append((opts["checked_prefix"], opts["ordered_product_loads"]))
    assert arms == [(False, False), (False, True), (True, False), (True, True)]


def test_indexed_range_controls_share_the_historical_decode_coordinate():
    from intentbench.studies.mechanisms import indexed_ranges

    req = request(indexed_ranges())
    assert req.workload == "flashinfer/decode" and req.seed == 0
    assert req.baseline == "flashinfer" and req.implementations[-1] == "flashinfer"
    assert len(req.implementations) == 5 and req.measurement.paired_rounds == 4
    assert set(req.implementations) <= resolve_workload(req).implementations.keys()
    arms = []
    for cfg in req.configurations.values():
        assert cfg["native"] == {"num_ctas": 1, "occupancy": 2, "opt_level": 3}
        opts = cfg["exits"]["cutile"]["options"]
        arms.append((opts["indexed_range_i32"], opts["fixed_indexed_views"]))
    assert arms == [(False, False), (False, True), (True, False), (True, True)]

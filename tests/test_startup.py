"""The cold and steady comparisons use the same bound launches."""
import numpy as np
import pytest

from intentbench.studies import startup
from intentbench.studies.interval_observation import distribution, inputs, lowering_tokens, observation_control
from intentbench.workloads.streaming import reference


def test_static_ir_counts_include_the_emitted_gpu_dialects():
    tokens = lowering_tokens('"ct_src.tile_dot" "triton_src.tile_dot" "ct_src.tile_dot" '
                             'triton@fragments block.prefix_split "dsa.panel_contract" cpu.segment_panel')
    assert tokens == {"block.prefix_split": 1, "cpu.segment_panel": 1, "ct_src.tile_dot": 2,
                      "dsa.panel_contract": 1, "triton_src.tile_dot": 1}


def test_interval_control_distinguishes_an_observable_from_a_global_mask():
    data = observation_control()
    lo, hi = data[-2:]
    p = distribution(data[:4], np.float64)
    mass = p[..., lo:hi].sum(-1)
    np.testing.assert_allclose(p @ data[2][..., 0:1], mass[..., None], atol=1e-14)
    np.testing.assert_allclose(mass[0, 0, -1], 91 / 257)
    uniform, inside, outside, moved = mass[0, :, -1]
    assert outside < moved < uniform < inside
    assert mass[0, 3, 191] > mass[0, 3, 192]
    assert np.all(mass[..., :lo] == 0)


def test_payback_needs_a_positive_saving():
    assert startup.amortize(8.5, .25, .125) == 68
    assert startup.amortize(8.51, .25, .125) == 69
    assert startup.amortize(-1, 2, 1) == 0
    assert startup.amortize(-1, 2, 2) is None
    assert startup.amortize(70, .09, .12) is None


def observation(policy, repeat, first, steady):
    identity = {"structures": {"test": "tile"}, "native": {"warps": 4},
                "row_id": list(startup.POLICIES).index(policy), "row_selection": policy}
    return dict(case="x", policy=policy, repeat=repeat, first_ms=first, wall_ms=first+1,
                selection={"runtime_identity": identity}, timing={"timer_floor_us": .5},
                rounds=[dict(round=i, median_ms=steady) for i in range(5)],
                warm={"first_ms": .1}, build_ms=.1, search_ms=.2, prepared_reuse_ms=.1,
                steady_ms=steady, frontend_ms=.1, prepare_ms=.1, publish_ms=.1,
                legal_structures=10, attempted=4, timed=4, mlir_compiles=2, contended=False)


def test_summary_is_complete_and_independent_of_order():
    rows = []
    for i in (1, 0, 2):
        rows.extend((observation("expanded", i, 20, .125), observation("model", i, 5, .5),
                     observation("default", i, 300 if i == 1 else 10, .25)))
    result = startup.summarize("triton", "x", rows, 3)
    assert result["relative_latency"] == 2
    assert result["within_five_percent"] is False
    assert result["policies"]["default"]["payback_calls"] == 20
    assert result["expansion_payback_calls"] == 80
    with pytest.raises(ValueError, match="each policy"):
        startup.summarize("triton", "x", rows[:-1], 3)
    rows[0]["contended"] = True
    assert startup.summarize("triton", "x", rows, 3)["status"] == "contention"


def test_payback_uses_complete_choice_and_discounts_timer_noise():
    a = [observation("model", i, 1, .520) for i in range(3)]
    b = [observation("model", i, 5.644, .519) for i in range(3)]
    for row in b:
        row["selection"]["runtime_identity"]["row_selection"] = "fixed"
    proof = startup.payback(a, b)
    assert proof["status"] == "same_config"
    assert proof["calls"] is None and proof["saving_ms"] == 0
    for row in b:
        row["selection"]["runtime_identity"]["native"]["warps"] = 8
        row["timing"]["timer_floor_us"] = 1.
    proof = startup.payback(a, b)
    assert proof["same_config_repeats"] == 0
    assert proof["calls"] is None and proof["status"] == "within_noise"
    for row in b:
        row["timing"]["timer_floor_us"] = .5
    assert startup.payback(a, b)["status"] == "measurable"
    for row in b:
        for sample in row["rounds"]:
            sample["median_ms"] = .519968
    assert startup.payback(a, b)["status"] == "within_noise"


def test_payback_pairs_before_summarizing_and_requires_stable_savings():
    a = [observation("model", i, 1, .5) for i in range(3)]
    b = [observation("default", i, 3, .4) for i in range(3)]
    for row in a:
        row["rounds"] = [dict(round=i, median_ms=v) for i, v in enumerate([1., 2., 3., 4., 5.])]
    for row in b:
        row["rounds"] = [dict(round=i, median_ms=v) for i, v in enumerate([.75, 1.75, .5, 3.75, 4.75])]
        row["rounds"].reverse()
    assert startup.payback(a, b)["calls"] == 8
    assert startup.payback(a[:1], b[:1])["status"] == "insufficient_repeats"
    for r in b[1]["rounds"]:
        r["median_ms"] = 7.
    assert startup.payback(a, b)["status"] == "inconsistent"
    b[1]["rounds"].pop()
    with pytest.raises(ValueError, match="unmatched"):
        startup.payback(a, b)


@pytest.mark.parametrize("bad", [{"pair": "changed"}, {"mlir_compiles": 1}, {"timed": 1}])
def test_warm_process_must_replay_without_search(tmp_path, monkeypatch, bad):
    first = {"pair": "same", "mlir_compiles": 0, "timed": 0}
    records = iter([first, {**first, **bad}])
    monkeypatch.setattr(startup, "isolated", lambda *args: next(records))
    with pytest.raises(ValueError, match="cold winner"):
        startup.run_case("triton", "softmax", tmp_path / "output", 1)


@pytest.mark.parametrize("q,k", [(257, 147), (129, 259)])
def test_full_and_panelled_oracles_agree_for_all_outputs(q, k):
    args = inputs((1, 2, q, k, 16))
    p = distribution(args, np.float64)
    reference_result = reference(None, (*args, 101, 152), high_precision=True)
    expected = (p @ args[2].astype("d"), -(p * np.log(np.where(p > 0, p, 1.))).sum(-1),
                (p * p).sum(-1), (p ** 3).sum(-1), p[..., 101:152].sum(-1))
    for a, b in zip(expected, reference_result, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
    args[2][..., -1, 0] = np.nan
    assert np.isnan(reference(None, args, high_precision=True)[0][..., 0]).all()

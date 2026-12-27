"""Check complete visible outputs independently of the device SDKs."""
import numpy as np
import pytest

from intentbench.loading import load_workload
from intentbench.studies.revision import statistics, transitions, decompositions
from intentbench.workloads import streaming, decomposition
from intentbench.model import Case


def test_worker_count_and_partial_moments_are_independent():
    from intentbench.studies.mechanisms import BLOCK, moment_workers, crossed_arms
    trial = moment_workers()
    arms = [trial.configurations[x] for x in crossed_arms(trial)]
    assert [(x["native"]["num_worker_warps"],
             x["nodes"]["block"]["optimizations"][BLOCK + "partial-moments"]) for x in arms] == [
        (4, False), (4, True), (8, False), (8, True)]
    assert all(a["native"]["occupancy"] == a["native"]["num_ctas"] == 1 for a in arms)


def test_interval_observation_keeps_the_full_normalization():
    from intentbench.studies.revision import interval_controls
    trials = list(interval_controls())
    workload = load_workload("streaming/interval_mass")
    assert len({t.path for t in trials}) == len(trials) == 8
    assert all(t.case in {case.name for case in workload.cases} for t in trials)
    assert all(len(t.implementations) == 3 and not t.check_only for t in trials)
    case = workload.cases[0]
    q, k, v, scale, lo, hi = workload.inputs(case, 257)
    q.fill(0)
    v.fill(0)
    v[..., lo:hi, :] = 1
    out, entropy, pair, triple, observed = workload.fp64_oracle(case, (q, k, v, scale, lo, hi))
    n = np.arange(1, q.shape[-2]+1)
    fraction = (np.clip(n, lo, hi) - lo) / n
    np.testing.assert_allclose(observed[0, 0], fraction)
    np.testing.assert_allclose(out[0, 0, :, 0], fraction)
    np.testing.assert_allclose(entropy[0, 0], np.log(n))
    np.testing.assert_allclose(pair[0, 0], 1/n)
    np.testing.assert_allclose(triple[0, 0], 1/(n*n))
    # An illegal global mask normalizes a nonempty observation to one.
    invalid = np.where(n > lo, 1., 0.)
    assert not np.allclose(observed[0, 0], invalid)
    assert not np.allclose(out[0, 0, :, 0], invalid)


def test_export_direct_contrasts_without_weighting_the_extra_shapes():
    from statistics import median

    from intentbench.studies.rebuild import _matched_attention
    from intentbench.studies.revision import interval_controls, statistics_controls

    def trial_rows(trial):
        auto = "intent:" + trial.target
        samples = {auto: [1, 1, 2, 2, 8], "triton:joint": [1, 2, 4, 4, 4],
                   "flash:split": [8] * 5, auto + "@joint": [3] * 5, auto + "@separate": [4] * 5}
        for arm in trial.implementations:
            choice = dict(structures={"partition": "128x64"}, row_id=0, native={"num_warps": 8})
            schedule = dict(budget=12, entries=[{}] * 7, cached=True)
            meta = dict(candidates=list(range(12)), selection=dict(runtime_identity=choice, schedule=schedule))
            yield dict(implementation=arm, metadata=meta, samples_ms=samples[arm], median_ms=median(samples[arm]))

    for t in (*statistics_controls(), *interval_controls()):
        rows = list(trial_rows(t))
        actual = {r["contrast"]: r for r in _matched_attention(t, rows)}
        first = actual["one_pass"]
        assert first["speedup"] == 2 and first["paired_speedup"] != 2
        assert first["generated_choices"] == 7 and first["generated_cached"]
        assert actual["split"]["speedup"] == 4
        if t.configurations:
            assert first["population"] == "main"
            assert actual["joint_update"]["speedup"] == pytest.approx(4 / 3)
            assert actual["joint_update"]["search_budget"] is None
            off = next(x for x in rows if x["implementation"].endswith("@separate"))
            off["metadata"]["selection"]["runtime_identity"]["native"]["num_warps"] = 4
            with pytest.raises(ValueError, match="partition or launch"):
                list(_matched_attention(t, rows))
        else:
            assert first["population"] == ("interval" if t.name == "interval_mass" else "head_count")
            assert "joint_update" not in actual
        rows[0]["metadata"]["selection"]["schedule"]["entries"] = [{}] * 13
        with pytest.raises(ValueError, match="budget"):
            list(_matched_attention(t, rows))


def test_matched_statistics_share_input_and_fix_the_outer_schedule():
    from intentbench.studies.interventions import configure
    from intentbench.studies.revision import statistics_controls

    cases = list(statistics_controls())
    assert len({t.path for t in cases}) == len(cases) == 28
    for t in cases:
        w = configure(load_workload(t.workload), t.configurations)
        assert t.baseline == "flash:split"
        assert t.options == {"schedule_search": {"budget": 12}, "by_members": True}
        assert set(t.implementations) <= w.implementations.keys()
        assert set(t.implementations[-2:]) == {"flash:split", "triton:joint"}
        assert t.name in ("attention_entropy", "attention_power", "attention_statistics")
        assert t.case in {x.name for x in w.cases}
        if t.tier in ("matched-few-heads", "matched-many-heads"):
            assert t.name == "attention_statistics" and len(t.implementations) == 3
            continue
        assert len(t.implementations) == 5 and not t.check_only
        original, = (x for x in statistics() if x.name == t.name and x.target == t.target
                     and x.tier == t.tier.removeprefix("matched-"))
        assert (original.case, original.seed) == (t.case, t.seed)
        a, b = t.configurations.values()
        assert a["native"] == b["native"]
        assert a["nodes"]["block"]["decisions"] == b["nodes"]["block"]["decisions"]
        left, right = (cfg["nodes"]["block"]["optimizations"] for cfg in (a, b))
        assert left == {**right, "levels/execution/block::joint-moment": False}
        assert right["levels/execution/block::joint-moment"]


@pytest.mark.parametrize("fields", [(0, 1), (0, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("split", [False, True])
def test_attention_controls_write_only_requested_outputs(fields, split):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA attention device")
    pytest.importorskip("triton")
    from intentbench.references.attention_statistics import prepare

    gen = torch.Generator().manual_seed(257)
    tensors = [torch.randn(1, 2, 129, 64, generator=gen).half().cuda() for _ in range(3)]
    scale = 0.125
    bounds = (47, 119) if 4 in fields else ()
    call = prepare((*tensors, scale, *bounds), split=split, tune=False, outputs=fields)
    call.compile()
    call.reset()
    call.launch()
    q, k, v = (a.double() for a in tensors)
    scores = (q @ k.transpose(-2, -1)) * scale
    weights = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
    expected = (weights @ v, -torch.special.xlogy(weights, weights).sum(-1),
                weights.square().sum(-1), weights.pow(3).sum(-1), weights[..., 47:119].sum(-1))
    for i, value in zip(fields, call.result(), strict=True):
        torch.testing.assert_close(value.double(), expected[i], atol=.002 if i == 0 else .0001, rtol=.002)


def test_authored_variants_resolve_to_exact_cases():
    from itertools import chain
    unique = set()
    for t in chain(statistics(), transitions(), decompositions()):
        assert t.path not in unique
        unique.add(t.path)
        workload = load_workload(t.workload)
        assert t.case in {x.name for x in workload.cases}
        assert set(t.implementations or ("intent:" + t.target,)) <= workload.implementations.keys()
        assert t.check_only or t.baseline in workload.implementations


@pytest.mark.parametrize("name", list(streaming.OBSERVABLES))
def test_visible_statistics(name):
    torch = pytest.importorskip("torch")
    w = load_workload("streaming/" + name)
    case = w.cases[0]
    inputs = w.inputs(case, 257)
    outputs = streaming.OBSERVABLES[name]
    actual = streaming._statistics(*(torch.from_numpy(x) for x in inputs[:3]),
                                   *inputs[3:], outputs=outputs)
    reference = w.fp64_oracle(case, inputs)
    if len(outputs) == 1:
        actual, reference = (actual,), (reference,)
    assert len(actual) == len(reference) == len(outputs)
    for k, y, expected in zip(outputs, actual, reference, strict=True):
        np.testing.assert_allclose(y.float().numpy(), expected, atol=.002 if k == 0 else 2e-6,
                                   rtol=.002 if k == 0 else 2e-6)


def test_reset_occurs_before_its_own_sample():
    workload = load_workload("order/segmented_moments")
    xs = np.array([[2, 3, -4, 5, 1]], "i")
    bits = np.array([[1, 1, 0, 0, 1]], "i")
    a, b = workload.oracle(workload.cases[0], (xs, bits))
    np.testing.assert_array_equal(a, [[2, 5, -4, 5, 6]])
    np.testing.assert_array_equal(b, [[4, 13, 16, 25, 26]])


def test_delta_reference_includes_every_emission_and_last_state():
    torch = pytest.importorskip("torch")
    case = Case("two", {"length": 2})
    q = torch.ones(1, 2, 1, 1, dtype=torch.bfloat16)
    v = torch.tensor([3., 5.], dtype=q.dtype).view_as(q)
    gate = torch.zeros(1, 2, 1, dtype=q.dtype)
    y, state = decomposition.reference(case, (q, q, v, gate, gate + .5, 1.))
    assert y.flatten().tolist() == [1.5, 3.25]
    assert state.shape == (1, 1, 1, 1) and state.item() == 3.25

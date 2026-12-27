"""The independent authored sources are distinct from the GGML tasks."""

import numpy as np
import pytest

from intentbench.implementations.independent_vector import external, sources
from intentbench.studies.historical import trials, unbound
from intentbench.workloads.independent_vector import AUTHORS, BASELINE, build


def test_independent_riscv_population():
    # The submitted decomposition emits the whole sequence and the outgoing
    # matrix state via a region scan, including the incoming state term.
    assert AUTHORS["causal_linear_attention_f32"] == "linear_attention_scan"
    assert AUTHORS["causal_attention_f32"] == "natural_attention_fold"
    cases = list(trials())
    assert not unbound()
    assert len([key for t in cases for key in t.records]) == 590
    aux = [t for t in cases if t.family == "cpu" and t.target == "rvv"]
    assert len(aux) == 6 and set(sources()) == set(AUTHORS)
    for t in aux:
        work = build(t.name)
        assert t.baseline == work.default_baseline == BASELINE
        assert work.cases[0].name == t.case
        assert t.measurement["cache"] == ("warm" if t.name.startswith("causal_") else "flush")
        assert t.seed == 0 and t.measurement["paired_rounds"] == 10


def test_external_source_required(tmp_path):
    from intentbench.model import EnvironmentUnavailable

    with pytest.raises(EnvironmentUnavailable, match="missing"):
        external("i8_gemv_bias", tmp_path)
    source = tmp_path / "i8_gemv_bias.c"
    source.write_text("/* exported source */")
    assert external("i8_gemv_bias", tmp_path) == source


@pytest.mark.parametrize("name,alternative,algorithm", [
    ("causal_linear_attention_f32", "intent:rvv@ordered", "causal_linear_attention"),
    ("causal_attention_f32", "intent:rvv@factored", "causal_attention_f32"),
])
def test_vector_authors_keep_the_historical_reference(name, alternative, algorithm):
    from intentbench.studies.revision import decompositions

    old, = (t for t in trials() if t.target == "rvv" and t.name == name)
    pair, = (t for t in decompositions() if t.target == "rvv" and t.name == name)
    assert (old.workload, old.case, old.seed, old.measurement) == (
        pair.workload, pair.case, pair.seed, pair.measurement)
    assert pair.baseline == alternative and not pair.records
    assert old.baseline == BASELINE and old.records
    work = build(name)
    assert set(pair.implementations) == {alternative, "intent:rvv"}
    assert work.implementations[alternative].prepare.args == (algorithm,)
    assert work.implementations["intent:rvv"].prepare.args == (AUTHORS[name],)


@pytest.mark.parametrize("name,rows", [("i8_gemm_bias", 128), ("i8_gemv_bias", 1)])
def test_integer_fixture_stream_matches_original(name, rows):
    torch = pytest.importorskip("torch")
    work = build(name)
    actual = work.inputs(work.cases[0], 0)
    generator = torch.Generator().manual_seed(0)
    for value, shape, bound, dtype in zip(
        actual,
        ((rows, 4096), (4096, 4096), (4096,)),
        (128, 128, 1024),
        (torch.int8, torch.int8, torch.int32),
        strict=True,
    ):
        expected = torch.randint(-bound, bound, shape, dtype=dtype, generator=generator)
        np.testing.assert_array_equal(value, expected.numpy())


@pytest.mark.parametrize(
    "name",
    ["q4_k_projection", "q4_k_projection_ime", "causal_attention_f32", "causal_linear_attention_f32"],
)
def test_original_rvv_outputs(name):
    w = build(name)
    (case,) = w.cases
    data = w.inputs(case, 0)
    out = w.oracle(case, data)
    if name.startswith("q4"):
        assert out.shape == (1, 4096) and np.isfinite(out).all()
    elif name.startswith("causal_linear"):
        assert [x.shape for x in out] == [(8, 128, 32), (8, 32, 32)]
    else:
        np.testing.assert_array_equal(out[:, 0], data[2][:, 0])

"""Finite FP64 workspace reuse must not change any field of the verdict."""
import json

import numpy as np
import pytest

from intentbench.harness import numerics as n


def compare_paths(monkeypatch, a, b, high, **kwargs):
    def run():
        return json.dumps(n.evaluate_outputs(a, b, high, **kwargs).to_dict(), sort_keys=True)
    actual = run()
    with monkeypatch.context() as patch:
        patch.setattr(n, "_dense_finite_inputs", lambda *args: False)
        expected = run()
    assert actual == expected


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("shape", [(), (17,), (257, 63)])
def test_every_metric_matches_masked_verifier(monkeypatch, dtype, shape):
    rng = np.random.default_rng(9087)
    gold = rng.normal(size=shape).T
    ref = gold.astype(dtype)
    actual = ref.copy(order="K")
    for amount in (0., .0002, 8.):
        actual.flat[-1] += amount
        saved = [x.copy() for x in (actual, ref, gold)]
        for spec in (None, n.ToleranceOverride(.001, .01, "finite test"),
                     n.ToleranceOverride(0., reason="exact", allow_same_fallback=False)):
            compare_paths(monkeypatch, actual, ref, gold, spec=spec)
        for x, old in zip((actual, ref, gold), saved):
            np.testing.assert_array_equal(x, old)


def test_dynamo_same_and_first_outlier_are_identical(monkeypatch):
    gold = np.ones((256, 257), np.float64)
    ref = np.full_like(gold, 1.01, dtype=np.float32)
    actual = np.full_like(ref, .99)
    for value in (.99, 1.3):
        actual[99, 0] = value
        compare_paths(monkeypatch, actual, ref, gold)


def test_override_may_match_fp64_and_gold_may_broadcast(monkeypatch):
    a = np.ones((3, 5), np.float32)
    b = np.full_like(a, 2.)
    exact = n.ToleranceOverride(0., reason="high-precision test", allow_same_fallback=False)
    compare_paths(monkeypatch, a, b, np.ones((1, 5), np.float64), spec=exact)
    assert n.evaluate_outputs(a, b, a.astype(np.float64), spec=exact).passed


def test_torch_bfloat16_all_finite_workspace(monkeypatch):
    torch = pytest.importorskip("torch")
    high = torch.randn((513, 127), generator=torch.Generator().manual_seed(402), dtype=torch.float64)
    b = high.bfloat16()
    a = b.clone()
    a[207, -2] += 3
    compare_paths(monkeypatch, a, b, high)


def test_special_values_and_sign_still_use_general_verifier(monkeypatch):
    def reject(*args):
        pytest.fail("entered dense finite comparator")
    monkeypatch.setattr(n, "_finite_errors", reject)
    a = np.array([1., -0.], np.float32)
    b = np.array([1., 0.], np.float32)
    assert not n.evaluate_outputs(a, b, b.astype(np.float64), check_signed_zero=True).passed
    for value in (np.nan, np.inf, -np.inf):
        a[0] = value
        assert not n.evaluate_outputs(a, b, b.astype(np.float64)).passed
    a = np.array([1.], np.float32)
    assert n.evaluate_outputs(a, a, np.array([np.inf])).passed
    empty = np.empty(0, np.float32)
    assert n.evaluate_outputs(empty, empty).passed

import numpy as np
import pytest

from intentbench.model import Case
from intentbench.workloads.training import oracle, prepare


def test_unbiased_running_and_population_saved_variance():
    x = np.array([[[1, 3, 5], [2, 2, 2]]], np.float16)
    values = (x, np.array([1., 2.]), np.array([0., 3.]),
              np.array([5., 0.]), np.array([2., 1.]), 1e-5, .25)
    rm, rv, y, center, inv = oracle(None, values)
    np.testing.assert_array_equal(rm, [4.5, .5])
    np.testing.assert_array_equal(rv, [2.5, .75])
    np.testing.assert_array_equal(center, [3., 2.])
    np.testing.assert_allclose(inv, 1 / np.sqrt(np.array([8/3, 0]) + 1e-5), rtol=1e-6)
    assert y.dtype == np.float16
    np.testing.assert_array_equal(y[0, 1], [3., 3., 3.])


def test_repeated_host_reference_starts_from_supplied_state():
    torch = pytest.importorskip("torch")
    from intentbench.fixtures.training import sample

    data = sample(0, shape=(5, 3, 11))
    case = Case("eager")
    expected = oracle(case, data)
    call = prepare("torch", case, data, None)
    for _ in range(2):
        call.reset()
        call.launch()
        actual = call.result()
        assert len(actual) == len(expected) == 5
        for result, target in zip(actual, expected):
            torch.testing.assert_close(result, target)

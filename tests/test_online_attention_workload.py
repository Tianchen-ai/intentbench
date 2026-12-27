"""Static checks for the original single-output online-attention workload."""

import numpy as np

from intentbench.loading import load_workload


def test_online_attention_is_registered_with_independent_oracle():
    workload = load_workload("attention/online")
    assert workload.name == "attention/online"
    assert workload.default_baseline == "triton"
    assert "triton" in workload.implementations
    assert "4x32x4096x4096x128" in {case.name for case in workload.cases}
    assert "intent:triton" in workload.implementations
    assert "intent:mojo" in workload.implementations
    assert workload.oracle is not None


def test_online_attention_oracle_preserves_output_shape_and_causality():
    workload = load_workload("attention/online")
    case = workload.cases[0]
    inputs = workload.inputs(case, 0)
    output = workload.oracle(case, inputs)
    assert output.shape == inputs[0].shape
    assert output.dtype == np.float16
    assert np.isfinite(output.astype(np.float32)).all()
    np.testing.assert_array_equal(output[:, :, 0], inputs[2][:, :, 0])
    q, k, v, scale = inputs
    v[:, :, 20:] += 4
    changed = workload.fp64_oracle(case, (q, k, v, scale))
    assert changed.dtype == np.float64
    np.testing.assert_allclose(changed[:, :, :20], output[:, :, :20], rtol=0.001, atol=0.001)
    assert not np.allclose(changed[:, :, -1], output[:, :, -1])

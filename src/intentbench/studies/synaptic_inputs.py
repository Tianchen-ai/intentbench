"""Inputs and independent forward checks for the delayed-reset protocol."""

import numpy as np


TIMED = {"short": (8, 16, 4096), "long": (32, 64, 8192), "tail": (16, 65, 4093)}
SHAPES = {"threshold": (2, 7, 67), **TIMED}


def inputs(case):
    b, t, f = SHAPES[case]
    rng = np.random.Generator(np.random.PCG64(6127 + t))
    x = rng.normal(.04, .25, (b, t, f)).astype("f")
    current = rng.normal(0, .25, (b, f)).astype("f")
    voltage = rng.normal(.25, .5, (b, f)).astype("f")
    if case == "threshold":
        near = (np.nextafter(np.float32(1), np.float32(0)), 1.,
                np.nextafter(np.float32(1), np.float32(2)))
        x[:, :, :6] = 0.
        current[:, :6] = 0.
        voltage[:, :3] = 0.
        voltage[:, 3:6] = near
        x[:, 0, :3] = near
        x[:, 1, :3] = .5
    return x, current, voltage


def oracle(values, *, premature=False):
    """Each operation rounds in FP32, including before a threshold test."""
    x, s, u = values
    events = np.empty_like(x)
    for i in range(x.shape[1]):
        s = np.add(x[:, i], np.multiply(np.float32(.5), s))
        raw = np.add(np.multiply(np.float32(.75), u), s)
        mask = np.greater(raw if premature else u, np.float32(1))
        u = np.subtract(raw, mask.astype("f"))
        events[:, i] = np.greater(u, np.float32(1))
    return events, s, u


def validate(outputs, expected):
    if len(outputs) != 3 or len(expected) != 3:
        raise ValueError("require all spikes and both final states")
    errors = []
    for i, (got, gold) in enumerate(zip(outputs, expected, strict=True)):
        if got.dtype != np.float32 or got.shape != gold.shape or not np.isfinite(got).all():
            raise ValueError(f"incorrect or missing output {i}")
        if i == 0:
            np.testing.assert_array_equal(got, gold)
        else:
            np.testing.assert_allclose(got, gold, rtol=2e-6, atol=2e-6)
        errors.append(float(np.max(np.abs(got - gold))))
    return errors


def check_snntorch(values, expected):
    """Optional cross-check with the public CPU module, outside the benchmark."""
    import torch
    import snntorch as snn

    x, s, u = (torch.from_numpy(v) for v in values)
    layer = snn.Synaptic(alpha=.5, beta=.75, threshold=1.,
                         reset_mechanism="subtract", reset_delay=True)
    with torch.no_grad():
        spikes = []
        for step in x.unbind(1):
            event, s, u = layer(step, s, u)
            spikes.append(event)
    return validate((torch.stack(spikes, dim=1).numpy(), s.numpy(), u.numpy()), expected)

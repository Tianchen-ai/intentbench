"""Unsplit definitions for all prefix outputs and final states."""
import numpy as np


def evaluate(name, data, *, high_precision=False):
    if name == "collision_mass":
        x, valid = data
        x = np.where(valid, x.astype(np.float64), -np.inf)
        maximum = x.max(axis=1, keepdims=True)
        weights = np.exp(x - np.where(np.isfinite(maximum), maximum, 0.))
        total = weights.sum(axis=1)
        distribution = weights / np.where(total[:, None] > 0, total[:, None], 1.)
        pair = np.einsum("ij,ij->i", distribution, distribution)
        return (pair, total) if high_precision else (pair.astype("f"), total.astype("f"))
    if name == "linear_scan":
        q, k, v, initial = (a.astype(np.float64) for a in data)
        state = initial.copy()
        outputs = np.empty_like(v)
        for t in range(q.shape[1]):
            state += k[:, t, :, None] * v[:, t, None, :]
            outputs[:, t] = np.einsum("bd,bdv->bv", q[:, t], state)
        return (outputs, state) if high_precision else (outputs.astype("f"), state.astype("f"))
    if name == "segmented_moments":
        events, keep = data
        total = np.zeros((2, len(events)), dtype=np.int64)
        output = np.empty((2, *events.shape), dtype=np.int32)
        for i, samples in enumerate(events.T.astype(np.int64)):
            total[:, keep[:, i] == 0] = 0
            total[0] += samples
            total[1] += samples ** 2
            output[:, :, i] = total
        return tuple(output)
    if name in ("backlog", "bounded_queue", "parallel_queues"):
        arrivals, initial, *args = data

        def advance(events, initial):
            state = initial.astype(np.int64)
            trace = np.empty_like(events)
            for t in range(events.shape[1]):
                state = np.maximum(0, state + events[:, t])
                if args:
                    state = np.minimum(state, args[0])
                trace[:, t] = state
            return trace

        result = advance(arrivals, initial)
        if name == "parallel_queues":
            return result, advance(arrivals - 2, initial + 5), advance(1 - arrivals, initial + 11)
        return result
    if name == "radix_pass":
        keys, payload, divisor, bins = data
        digits = (keys // divisor) % bins
        order = np.argsort(digits, axis=1, kind="stable")
        offsets = np.zeros((len(keys), bins + 1), dtype=np.int32)
        for row, ds in enumerate(digits):
            offsets[row, 1:] = np.bincount(ds, minlength=bins).cumsum()
        return (np.take_along_axis(keys, order, axis=1),
                np.take_along_axis(payload, order, axis=1), offsets)
    if name == "index_add":
        base, indices, source = data
        output = base.astype(np.float64)
        np.add.at(output, indices, source)
        return output if high_precision else output.astype("f")
    raise KeyError(name)

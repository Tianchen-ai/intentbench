"""Well-typed, intentionally incorrect algebra used only in control runs."""
from importlib import import_module

import intentdsl as I


def programs(examples):
    power = import_module(".reductions.power", examples.__name__)
    summarize_power = power.summarize_power
    scan = import_module(".recurrences.segments", examples.__name__)
    segment_update = scan.segment_update
    compose_updates = scan.compose_updates
    apply_update = scan.apply_update
    emit_segment = scan.emit_segment
    append_transition = import_module(".recurrences.queues", examples.__name__).append_transition

    @I.fn
    def wrong_exponent(a, b):
        peak = I.maximum(a.peak, b.peak)
        safe = I.select(peak > -I.inf, peak, 0.0)
        u, v = I.exp(a.peak - safe), I.exp(b.peak - safe)
        # The mass uses the first power. The second moment needs the square.
        return I.record(peak=peak, mass=u * a.mass + v * b.mass, power=u * a.power + v * b.power)

    @I.kernel
    def linear_rescaling(scores: I.In[I.f32, ("R", "T")], visible: I.In[I.i32, ("R", "T")],
                         probability: I.Out[I.f32, ("R",)], mass: I.Out[I.f32, ("R",)]):
        rows = scores.dim(0)
        zero = I.zeros((rows,), dtype=I.f32)
        empty = I.record(peak=I.full((rows,), -I.inf, dtype=I.f32), mass=zero, power=zero)
        stats = I.region_fold((scores[:, :], visible[:, :]), axis=1, identity=empty,
                              summarize=summarize_power, combine=wrong_exponent)
        total = I.select(stats.mass > 0.0, stats.mass, 1.0)
        probability[:] = stats.power / (total * total)
        mass[:] = stats.mass

    @I.fn
    def restart(q, k, v, pos, incoming):
        # Every generated initial state equals seven. This is correct only
        # for the very first segment. The terminal state update is untouched.
        return emit_segment(q, k, v, pos, incoming * 0.0 + 7.0)

    @I.kernel
    def restart_emission(q: I.In[I.f32, ("B", "T", "D")],
                         k: I.In[I.f32, ("B", "T", "D")],
                         v: I.In[I.f32, ("B", "T", "V")],
                         initial: I.In[I.f32, ("B", "D", "V")],
                         out: I.Out[I.f32, ("B", "T", "V")],
                         final: I.Out[I.f32, ("B", "D", "V")]):
        positions = I.indices(I.domain(0, q.dim(1)))
        for b in I.parallel(q.dim(0)):
            zero = I.zeros((q.dim(2), v.dim(2)), dtype=I.f32)
            emitted, state = I.region_scan(
                (q[b, :, :], k[b, :, :], v[b, :, :], positions), axis=0,
                summarize=segment_update, combine=compose_updates, identity=zero,
                initial=initial[b, :, :], apply=apply_update, emit=restart,
            )
            out[b, :, :] = emitted
            final[b, :, :] = state

    @I.fn
    def prepend(left, right):
        return append_transition(right, left)

    @I.kernel
    def reverse_operands(arrivals: I.In[I.i32, ("B", "T")], initial: I.In[I.i32, ("B",)],
                         levels: I.Out[I.i32, ("B", "T")]):
        for row in I.parallel(arrivals.dim(0)):
            delta = arrivals[row, :]
            zero = I.i32(0)
            prefix = I.scan(I.record(delta=delta, floor=I.maximum(delta, zero)), axis=0,
                            identity=I.record(delta=zero, floor=zero), combine=prepend)
            levels[row, :] = I.maximum(initial[row] + prefix.delta, prefix.floor)

    return {p.name: p for p in (linear_rescaling, restart_emission, reverse_operands)}

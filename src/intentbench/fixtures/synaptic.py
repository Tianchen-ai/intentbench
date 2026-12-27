"""One source body for a second-order integrate-and-fire layer."""

import intentdsl as I


@I.kernel
def synaptic(
    x: I.In[I.f32, ("B", "T", "F")],
    current: I.In[I.f32, ("B", "F")],
    voltage: I.In[I.f32, ("B", "F")],
    events: I.Out[I.f32, ("B", "T", "F")],
    final_current: I.Out[I.f32, ("B", "F")],
    final_voltage: I.Out[I.f32, ("B", "F")],
):
    for b in I.parallel(x.dim(0)):
        for f in I.parallel(x.dim(2)):
            s = current[b, f]
            u = voltage[b, f]
            for t in I.ordered(x.dim(1)):
                reset = I.select(u > 1.0, 1.0, 0.0)
                s = 0.5 * s + x[b, t, f]
                u = 0.75 * u + s - reset
                events[b, t, f] = I.select(u > 1.0, 1.0, 0.0)
            final_current[b, f] = s
            final_voltage[b, f] = u

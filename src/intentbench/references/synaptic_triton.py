"""Independent fused GPU control for batched synaptic state propagation."""

import triton
import triton.language as tl


@triton.jit
def step_sequence(x, synapse, membrane, spikes, last_s, last_u,
                  steps, features: tl.constexpr, BLOCK: tl.constexpr):
    strip = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = strip < features
    row = tl.program_id(1)
    offsets = row * features + strip
    s = tl.load(synapse + offsets, active, 0.)
    u = tl.load(membrane + offsets, active, 0.)
    fired = (u > 1.).to(tl.float32)
    start = row * steps * features + strip
    for t in range(steps):
        base = start + t * features
        x_t = tl.load(x + base, active, 0.)
        s = s * .5 + x_t
        u = u * .75 + s - fired
        fired = (u > 1.).to(tl.float32)
        tl.store(spikes + base, fired, active)
    tl.store(last_s + offsets, s, active)
    tl.store(last_u + offsets, u, active)

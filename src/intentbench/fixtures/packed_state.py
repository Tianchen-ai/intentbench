"""Sequence-aware propagation across chunks of a packed batch."""

import intentdsl as I


@I.kernel
def packed_state_passing(
    updates: I.In[I.f32, ("B", "C", "H", "D")],
    decay: I.In[I.f32, ("B", "H", "C")],
    initial: I.In[I.f32, ("B", "H", "D")],
    sequence: I.In[I.i32, ("B", "T")],
    incoming: I.Out[I.f32, ("B", "C", "H", "D")],
    final: I.Out[I.f32, ("B", "H", "D")],
    chunk_size: I.Constexpr[I.index] = 128,
):
    """Each update already covers only the final sequence in its chunk."""
    I.require(chunk_size > 0)
    I.require(updates.dim(1) == I.ceildiv(sequence.dim(1), chunk_size))
    for b in I.parallel(updates.dim(0)):
        for h in I.parallel(updates.dim(2)):
            for feature in I.parallel(updates.dim(3)):
                state = initial[b, h, feature]
                previous = I.i32(0)
                for t in I.ordered(updates.dim(1)):
                    incoming[b, t, h, feature] = state
                    end = I.minimum((t + 1) * chunk_size, sequence.dim(1))
                    current = sequence[b, end - 1]
                    retain = I.select(current == previous, I.exp(decay[b, h, t]), 0.0)
                    state = retain * state + updates[b, t, h, feature]
                    previous = current
                final[b, h, feature] = state

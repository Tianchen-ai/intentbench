# Packed state passing

This study tests transfer of an ordered recurrence to a new author program.
Fix the inputs, reference and measurements first. Build the variant after
freezing the compiler. The only permitted choices are the same public
compilation and tuning options for all inputs. Keep the first result if
the compiler needs further work.

## Operator

A row identifies one head in one batch. A chunk supplies a vector update,
a log decay and a run of token sequence identifiers. Identifiers start at
zero, increase at a new sequence and never wrap or repeat across sequences.
Use the identifier of the final **valid** token of each chunk.

The incoming state of a chunk is published *before* processing its update.
The new state is the chunk update plus the old state multiplied by the
exponentiated log decay if the identifier at the end of the chunk has not
changed. Otherwise the coefficient is zero. The identifier before the
first chunk is zero. Return all incoming states and the final state.
This defines the interface of the bundled Mamba
[`_state_passing_fwd`](../src/intentbench/references/state-spaces-mamba/mamba_ssm/ops/triton/ssd_state_passing.py).
When two sequences meet inside a chunk, the upstream calculation supplies
only the update contributed by the last sequence in that chunk.

## Inputs and checks

Use one batch, 32 heads, 8 or 32 chunks of 128 tokens, and 8192 FP32
features per head (a 64 by 128 state). For aligned boundaries start a new
sequence every 256 tokens. For internal boundaries shift successive cuts by
`-17, +37, -63, +91` tokens cyclically, preserving the total length and
number of sequences. The two cases reuse the same underlying token values.

Use NumPy PCG64 with seed `2171 + chunks`. Draw the initial state, token
features and token basis vectors from centered normals with standard
deviation 1/8, then independent token log decays uniformly in
`[-1.25/128, -0.25/128]`. In FP64, form the per-chunk update by summing
token outer products weighted by the exponential of the subsequent log
decay through the chunk end. Restrict the sum to the last sequence as
specified above. Supply contiguous FP32 arrays for the update, total log
decay and initial state, with a dense int32 identifier array. Token
preparation is common to all participants and outside state passing.

- Check every incoming state and the final state against an independent
  FP64 evaluation of the interface, using absolute and relative tolerances
  of `1e-5`. Check selected features against the direct token recurrence.
- Include no reset, nonzero initial state, consecutive changes, more than
  one boundary inside a chunk, and a final chunk containing 17 tokens.
- Perturb the first sequence only. An incoming state before the first
  changed chunk is allowed to depend on that sequence. The state leaving
  the chunk that crosses the boundary and all later states must agree.
  A control that ignores the identifiers must detectably leak history.

## Measurements

Use the same author definition on H100 Triton, H100 cuTile, x86 Mojo with
eight threads, and MLU BANG C. The four timed cases per exit cross the two
chunk counts and the two boundary placements. Allow at most six complete
generated schedules, matching the native reference's six declared block
sizes. Keep the actual count, selected schedule and launch organization.
Do not hand-select a configuration or edit target code.

Time the complete prepared operator, including both outputs, using the
device's normal paired measurement protocol. On H100 compare with the
bundled Triton implementation with sequence identifiers and initial state
enabled. Report the reference time divided by the generated time per case
and its geometric mean by exit. Use parity as a performance target. On
each device report latency and useful bytes per second, counting the
initial state, chunk updates, incoming states and final state once each.
This quantity excludes metadata and is not measured memory traffic.

Measure the no-reset input separately against the ordinary state passing
program at each length. This comparison estimates the cost of supporting
boundaries. It cannot replace a same-task comparison. Inspect the emitted
loop and launches to see whether the state stays local as chunks advance.

## Running the study

Use the normal Bench environment with `INTENT_ROOT` pointing to the
IntentDSL source checkout and its compiled library available. Choose one
of `triton`, `cutile`, `mojo` or `bangc` on its execution host. For Mojo,
set `INTENT_CPU_THREADS=8` and pin the process to eight physical cores.
The GPU comparison also requires Triton for the bundled reference.

```sh
target=triton
for chunks in 8 32
do
  python -m intentbench.studies.packed_state --target "$target" \
    --chunks "$chunks" --output "results/packed/$target"
done
```

Run each length in its own process so the reference can choose a block
size independently. Use a fresh directory for a second experiment. Add
`--check-only` for validation without paired measurement. Each record
includes the two output errors and selected execution plan. The timed
records include raw paired samples. Generated files alongside them show
the actual access and state update order.

The aligned and internal layouts are paired with the bundled reference
on GPU. On CPU and MLU they are paired with each other to measure two
boundary placements with equal work. The ordinary control uses the same
input without boundaries on all four exits. The short final chunk and
the perturbation check are correctness tests only. Preserve the original
records if a compiler change motivates a follow-up measurement.

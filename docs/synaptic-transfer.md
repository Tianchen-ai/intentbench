# Transfer of a second-order spiking neuron

## Question and interface

Can the existing ordered-state compiler preserve two coupled states, a
per-feature decision and every intermediate event in a different algorithm
family? Use the [snnTorch Synaptic](https://snntorch.readthedocs.io/en/latest/snn.neurons_synaptic.html)
forward equations with subtraction, delayed reset, no inhibition, no
quantization and no gradients. The public module provides a separate
semantic check (snnTorch 1.0.0). This study concerns the neuron update,
excluding the layer that produced the input currents.

The input is a contiguous FP32 tensor of shape (batch, steps, features)
with two contiguous FP32 initial states of shape (batch, features). The
threshold is one. Use a synaptic decay of 0.5 and a membrane decay of 0.75.
At each step read the reset bit from the **previous** voltage, with strict
greater-than. Multiply the old current by its decay and add the input.
Multiply the old voltage by its decay, add the **new** current and subtract
the reset bit. Publish the strict threshold comparison of the new voltage
as FP32. Return all these events and both final states. Use ordinary FP32
operations without fast math. Every feature has its own state.

## Inputs and checks

Use NumPy PCG64, seed 6127 + steps. Draw the input, initial current and
initial voltage in that order from normal distributions with (mean,
standard deviation) of (0.04, 0.25), (0, 0.25), (0.25, 0.5), respectively.
Convert each array to FP32. Time three workloads:

- (8, 16, 4096) for short streams
- (32, 64, 8192) for sustained work
- (16, 65, 4093) for incomplete feature strips

Use an additional (2, 7, 67) correctness case with exact threshold ties,
the two adjacent FP32 values, and a delayed reset. Independently compute
each step with array operations, rounding each intermediate to FP32. Require
every event to agree exactly and compare both final states with absolute
and relative tolerances of 2e-6. Check a second execution split at the middle
using the first part's final states as inputs to the second. Include a
negative control that subtracts a reset based on the current pre-reset
voltage instead of the prior one. It must fail the boundary case.

## Transfer and timing

Fix the compiler before writing the new author program. Use one IntentDSL
definition, the ordinary public JIT with a budget of six complete choices,
no per-case overrides, no edits to the generated targets and no new
compiler rules. Record the first results even if performance needs further
work. Check the emitted programs for independent feature work and a
device-side time loop. Retain native code and launch information.

Run Triton and cuTile on H100, Mojo on eight Xeon cores and BANG C on
MLU370. Compare to independent fused implementations with the same inputs
and three outputs. The GPU control uses Triton with (block, warps) pairs
(64, 1), (128, 2), (256, 4), (512, 4), (1024, 4), (2048, 8). The CPU
control uses OpenMP and SIMD with contiguous feature strips of 128, 256,
512, 1024, 2048 or 4096 elements. The MLU control uses BANG C and NRAM
strips of 256, 512, 1024, 2048, 4096 or 8192 elements. Each control keeps
its two state arrays local and advances once through time. Check all
candidate outputs. Select the reference using the median of three
interleaved rounds. Use fresh, paired rounds to compare winners.

Measure the full prepared operator, including all publications. Use six
paired rounds, 50 cold-cache CUDA graph samples per round, or seven warm
native samples per round on CPU and MLU. The CPU uses eight threads for
both implementations. Exclude compilation, input creation and numerical
checks. Use the median paired ratio of reference to generated latency,
the geometric mean across the three timed shapes per exit and each
individual latency. Aim for parity with the fused control. Preserve
slower results, failures, and the reason for any invalid run.

## Running the study

Run the targets separately on their named hardware in a fresh output
directory. Use the same installed compiler for a transfer comparison.
The public CPU check requires PyTorch and the optional snnTorch 1.0.0
package. On MLU, set `NEUWARE_HOME` to the toolkit used by PyTorch MLU.

```sh
INTENT_CPU_THREADS=8 OMP_NUM_THREADS=8 taskset -c 0-7 \
    python -m intentbench.studies.synaptic --target mojo --verify-snntorch --output runs/mojo
python -m intentbench.studies.synaptic --target triton --output runs/triton
python -m intentbench.studies.synaptic --target cutile --output runs/cutile
python -m intentbench.studies.synaptic --target bangc --output runs/bangc
```

Select eight available physical cores on the same CPU socket for the first
command. Use an idle device for timings. For a small functional check add
`--case threshold --check-only`. The latter skips the reference search
timings and the paired comparison. The public JIT still selects its
configuration. Test the full workload by omitting both options.

Each directory contains a JSON record per case and the generated source
for the complete sequence and each half. Keep a separate directory for
each compiler revision. The following example reconstructs a target's
geometric mean from all three measured cases without a device.

```python
import json
from pathlib import Path
from statistics import geometric_mean
from intentbench.studies.synaptic import TIMED, results

directory = Path("runs/mojo")
records = [json.loads((directory / f"{name}.json").read_text()) for name in TIMED]
ratios = [results(r)["reference_over_generated"] for r in records]
print(ratios, geometric_mean(ratios))
```

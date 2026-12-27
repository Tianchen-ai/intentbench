# IntentBench

IntentBench is the independent evaluation harness for IntentDSL. It owns workloads, references, providers, correctness checks, timing, provenance, and result tables. The compiler owns lowering and source generation.

## Public target names

`intent:triton`, `intent:cutile`, `intent:mojo`, `intent:bangc`, and `intent:rvv` are discovered from the compiler manifest. Reference implementations are registered separately.

## Running a check

    PYTHONPATH=../intentdsl/python:src \
    INTENTDSL_LIBRARY=../intentdsl/build/libintentdsl.so \
    python -m intentbench.cli list --json

Formal runs use the same CLI for checking and timing. Every result records the workload, case, implementation, compiler package identity, numerical verdict, timing scope, and environment.

## Design rules

- Workloads declare shapes and semantic domains in Python.
- References remain independent from the IntentDSL implementation.
- Backends are selected from the public exit manifest.
- SDKs are imported lazily inside provider preparation.
- Inputs, outputs, generated source, configuration, and toolchain versions remain in the run directory.
- Statistics and comparisons are produced from recorded measurements.

An optional external GPU supervisor can reserve a CUDA timing window.
When `GPU_WINDOW_SOCKET` is supplied by the launcher, the worker imports
`gpu_window_client.timing_window` and passes it the selected device UUID.
Each comparison uses one window across all paired rounds. Compilation,
the first call and output validation stay outside the window. The supervisor
owns scheduling and restoration. Its report is saved in `metadata.gpu_window`
alongside the independent contention check. Without a launcher the worker
requires no additional package or privilege.

For clock diagnostics on CUDA, set `INTENT_BENCH_CUDA_CLOCKS=1` before
running a paired study. The worker uses the driver NVML library to read
the SM clock before and after each participant's batch. When available,
the same snapshots include the reported board power and clock event
flags. Inspect `metadata.rounds[].cuda_clocks` alongside the raw samples.
Snapshots are outside the timed events and include elapsed time since
the reader opened. They describe the batch boundaries only. The worker
does not change clock or power settings.

Use `results/` for checked-in historical tables and a separate output root for new measurements.

## Artifact suites

After installing both packages, run a representative set of the registered
`historical`, `product` and `revision` studies on the selected device. The
`artifact` suite preserves each case, target, baseline, seed and control.
`list --kind workloads` retains the full inventory, including optional providers.

```bash
python -m intentbench.cli run --suite artifact --model x86 --target mojo --plan
python -m intentbench.cli run --suite artifact --model x86 --target mojo \
  --device cpu --threads 8 --check-only --check-reference --output artifact-x86
intentbench artifact rebuild artifact-x86 --output tables-x86
intentbench artifact rebuild artifact-x86 --output tables-x86 --verify
```

See [artifact suites](artifact-suites.md) for device profiles, controls,
timing and offline reconstruction. Each study writes its own raw results and worker logs. A check-only
run establishes numerical evidence and has no latency or speedup.

## Projection and ordered-state transfer

The [transfer study](projection-transfer.md) checks the same seven
programs on the five exits and compares two legal schedules of a Gram
product. Each invocation saves the generated code and observations.

## Additional RISC-V CPU comparisons

The six rows in `historical --model RISC-V --family cpu` use the independent
authored vector and matrix implementations. The separate `--model K1 --family riscv`
rows compare against GGML. Both use the public IntentDSL RVV exit.

Export the original external references once, on a build host with the submitted
Weft frontend and compiler. `VECTOR_SOURCES` is the comparison source tree under
`cpu/baselines/weft`. Keep the output directory outside this repository.

```bash
python tools/prepare_vector_references.py --sources "$VECTOR_SOURCES" \
  --frontend "$WEFT_PYTHON" --compiler "$WEFT_COMPILE" --output "$REF_DIR"
```

On the board point `INTENT_BENCH_VECTOR_REFERENCES` at that directory. Bench
checks each C file against `references/vector_sources.json` and compiles it
with clang-18 and the native timing wrapper. The reference compiler is never
loaded by the product. Pin one core. The original vector profile requires
VLEN 128. The IME profile requires VLEN 256 and a SpacemiT IME1 core.
Select a compatible row explicitly, for example

```bash
python -m intentbench.cli run --suite historical --family cpu --model RISC-V \
  --target rvv --device cpu --threads 1 --select i8_gemv_bias --output "$OUTPUT"
```

The two projection arms include activation quantization. The reference
allocates and frees its Q8_K scratch inside the clock. Attention keeps its
warm-cache protocol. Integer products and projections evict 64 MiB before
each invocation. Ten paired rounds retain the two independent sample sets.

## Measuring SM90 matrix costs

Use an idle device with Torch, Triton and host tensor descriptors. Run the
two probes in separate output directories.

```bash
python -m intentbench.calibration.triton "$OUTPUT/read" --device cuda:0 --profile sm90-read --reuse-only
python -m intentbench.calibration.byte_panels "$OUTPUT/byte" --device cuda:0 --profile sm90-byte
```

The read probe compares a single pass, repeated requests and a stream
larger than the last-level cache. The byte probe checks eight integer
products against a CPU reference before timing them. It keeps the grid
and output tile fixed, changes the contraction depth and step, and
records graph timings in `chains.json`. The fitted costs in `samples.json`
include pipeline effects. Review their signs and spread before using
them for a target profile. Both probes leave installed profiles and
operator measurements unchanged.

## Measuring MLU370 costs

Install the matching IntentDSL and Bench packages and activate a Neuware
environment with `cncc`, `torch` and `torch_mlu`. Run on an idle device.

```bash
python -m intentbench.calibration.bangc "$OUTPUT" --device mlu:0 --profile mlu370
```

This builds the calibration program with the installed BANG C division
implementations. It measures launches, DMA, synchronization, reductions and
arithmetic on the selected device. Compare the raw `samples.json`, transfer
fits and `mlu370.calibration.json` with the compiler profile. The command
leaves the installed profile unchanged. These microbenchmarks do not count
as operator timings.

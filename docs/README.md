# IntentBench handbook

**English** · [简体中文](README.zh-CN.md)　·　[Project](../README.md)　·　[Examples](../examples/README.md)　·　[Read online](https://tianchen-ai.github.io/intentbench/)

A workload states what to compute. Each participant supplies a way to run it. The oracle decides correctness, while a timing baseline supplies the numerator of a ratio. The oracle and baseline can be different programs.

## 01  Plan without a device

```sh
python -m pip install intentbench
intentbench list --kind workloads --json
intentbench run --suite artifact --model x86 --target mojo --plan
intentbench run --suite artifact --model H100 --target triton --plan
```

Python 3.10 or later and NumPy are sufficient. A plan lists the selected case, seed, implementation and comparator. Selecting a single exit is useful when several target runtimes are available. Install `intentbench[compiler]` for IntentDSL programs. Each participant also needs its hardware and runtime.

| Suite | Question |
| --- | --- |
| `artifact` | Can this host run representative registered workloads? |
| `historical` | How do the registered paper workloads perform under their own protocols? |
| `product` | Do the supported families work on regular and tail inputs? |
| `revision` | How do transfer, legality, attribution and configuration selection behave? |

## 02  Write a workload

Save the following as `center.py`. Both implementations receive the same input contract. Compute the reference from the original values with higher precision. The small and uneven shapes test the same rule at different boundaries.

```python
import numpy as np
from intentbench import Case, Workload, callable_implementation

def inputs(case, seed):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(4, case.parameters["width"])).astype("float32"),)

def center(x):
    return x - x.mean(axis=1, keepdims=True)

def other(x):
    return x - x.sum(axis=1, keepdims=True) / np.float32(x.shape[1])

def reference(case, values):
    x = values[0].astype("float64")
    return (x - x.mean(axis=1, keepdims=True)).astype("float32")

bench = Workload(
    "center", [Case("small", {"width": 32}), Case("tail", {"width": 119})],
    inputs=inputs, oracle=reference, family="reduction",
    implementations={"mean": callable_implementation("mean", center),
                     "sum": callable_implementation("sum", other)},
)
```

Use the checked-in [example](../examples/center.py) from the repository root. The numerical check runs first. Timing uses a separate output directory.

```sh
intentbench run examples/center.py:bench --impl mean,sum --device cpu \
  --check-only --output output/check
intentbench run examples/center.py:bench --impl mean,sum --baseline mean \
  --case tail --device cpu --scope host_call --timing host \
  --paired-rounds 6 --warmup 3 --samples 15 --output output/paired
```

Both operations are tiny. These commands teach how to read a result. The timing includes Python and NumPy dispatch. For a mutable implementation set `mutable=True` and include every changed object in the output contract. The [stateful example](../examples/custom.py) returns a matrix and a running state.

## 03  Read the run directory

| File | What to inspect |
| --- | --- |
| `report.html` | Start with the verdict and the compared cases. |
| `results.csv` | Filter by workload, case, implementation and scope before grouping. |
| `results.json` | Inspect sample times, paired rounds, output checks, cache policy and environment. |
| `worker.log` | Read this when a participant could not prepare or run. |

A passing check-only run has no latency. A missing SDK is an environment outcome. A successful compile does not establish correct outputs. If dispersion is large, inspect the raw rounds, synchronization and any contention warnings before interpreting a small effect.

## 04  Select the measurement boundary

Use `host_call` to include dispatch visible to a caller. Use `operator` with the registered timer for a complete device operation. Count every required kernel, transformation and merge. Keep compilation and trial selection separate from steady execution. A CUDA graph is appropriate only if every selected participant can replay the requested work inside the graph.

In a paired study, divide the baseline latency by the participant latency within the specified protocol. A ratio above one favors the participant. Aggregate ratios geometrically over a fixed set of comparable tasks. The [library comparison](assets/table5.csv) pairs each generated target with its own reference measurement.

![FlashInfer](assets/flashinfer.png)

## 05  Run a hardware profile

```sh
intentbench run --suite artifact --model x86 --target mojo \
  --device cpu --threads 8 --check-only --check-reference --output output/x86
intentbench artifact rebuild output/x86 --output output/tables
```

This example requires a configured CPU host and registered references. Replace the model and target together using the [profile table](artifact-suites.md). Device labels include `H100`, `RTX 5090D`, `x86`, `K1`, `RISC-V` and `MLU370`. Read [operations](operations.md) for native prerequisites. A check-only reconstruction cannot produce timing claims.

## 06  Separate two compiler decisions

For two outer schedules and two local choices, denote the four times by A, B, C and D in row-major order. A/B and C/D measure the local effect under each schedule. Their ratio (C/D)/(A/B) measures interaction. In the [Q4_K example](assets/interactions.csv) the two local gains are 3.047× and 2.099×. A factor below one means that the second schedule reduces the marginal local gain.

![Conditional effects](assets/interactions.png)

Keep whole paired rounds together when estimating intervals. Inspect actual work, generated code and resource use. Two controls that emit the same operations cannot identify the requested effect.

[Profiles](artifact-suites.md) · [Benchmark design](bench.md) · [Projection transfer](projection-transfer.md) · [Packed state](packed-state-study.md) · [IntentDSL](https://github.com/Tianchen-ai/intentdsl)

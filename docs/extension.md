# Add a reference or a new workload

**English** · [简体中文](extension.zh-CN.md) · [Handbook](README.md) · [Run locally](start.md)

## Extend an existing call

Look up the public workload name with `intentbench list --kind workloads`. Keep its inputs, call signature, required effects and comparison policy. Supply a new implementation instead of changing the reference to match the candidate. [custom_softmax.py](../examples/custom_softmax.py) demonstrates this route for a GPU row reduction.

The device path can initialize modules or allocate scratch storage during preparation. Time the work required by the invocation. If an input layout needs conversion each time, the conversion belongs to the operator. For a mutable case, reset or reconstruct its state as described by the workload.

## Define a new contract

[center.py](../examples/center.py) is a self-contained template. Start with a deliberately small shape, then add a non-divisible shape. Make `inputs(case, seed)` deterministic. Return the expected output from `oracle(case, values)`. A separately written expression, often in higher precision, can detect a wrong transformation shared by two candidates.

[custom.py](../examples/custom.py) is a useful second template. It declares a mutable implementation. Its oracle computes two outputs and specifies its floating-point comparison. To see why this matters, consider a function that computes the matrix correctly but writes the old state back unchanged. A check that observes only the matrix would accept it.

## Register a family

| File | Responsibility |
| --- | --- |
| [Registry](../src/intentbench/registry.py) | Locate the workload and build it only on demand. |
| [Workloads](../src/intentbench/workloads/) | Generate inputs, set shapes and define output semantics. |
| [Providers](../src/intentbench/providers/) | Advertise an independent implementation and its supported input domain. |
| [References](../src/intentbench/references/) | Hold source and attribution for third-party programs. |
| [Harness](../src/intentbench/harness/) | Establish the timer, cache and pairing boundary. |

Use the [contributing guide](../CONTRIBUTING.md) for tests. The [compiler manual](https://tianchen-ai.github.io/intentdsl/wiki/) describes the other side of the binding.

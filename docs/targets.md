# Select a device and prepare the references

**English** · [简体中文](targets.zh-CN.md) · [Handbook](README.md) · [Examples](../examples/README.md)

Run on the machine that owns the selected target. Install `intentbench[compiler]` for the compiler bindings. A target toolchain produces code for one device. A reference library supplies a second implementation of the same operation. Both are required for a paired run.

| Model argument | Target argument | Machine and optional dependencies |
| --- | --- | --- |
| `H100` or `"RTX 5090D"` | `triton` or `cutile` | CUDA, compatible PyTorch and kernel toolchain. Histogram comparisons also require CUDA C++, CUB and Thrust. |
| `x86` | `mojo` | CPU, a Mojo toolchain, native compiler and ATen where requested. Select physical cores on one NUMA node for a shared-memory run. |
| `K1` | `rvv` | One RISC-V core with vector support, C compiler and GGML headers and libraries. |
| `RISC-V` | `rvv` | The independent 128-bit vector profile uses external comparison sources. It has different cases from K1. |
| `MLU370` | `bangc` | Neuware, CNCC, CNRT and the torch-mlu stack. CNNL and other libraries are required for their own rows. |

## Before running

```sh
intentbench run --suite artifact --model H100 --target triton --plan
intentbench run --suite product --select relu --target triton --device cuda:0 --plan
intentbench run --suite revision --family attribution --select q4_projection \
  --target mojo --device cpu --threads 8 --jobs 1 --seed 0 --plan
```

A plan checks the filters without using hardware. The product suite explicitly registers target and reference pairs. For instance, the ReLU case can choose Triton against cuTile. The Softmax product selects cuTile against Triton. A filter that requests an unsupported pair returns no trials.

## Check on the execution host

```sh
intentbench run --suite artifact --model x86 --target mojo --device cpu \
  --threads 8 --check-only --check-reference --output output/check-x86
intentbench artifact rebuild output/check-x86 --output output/x86-tables
```

The second command summarizes the output checks. For a timed comparison, choose a separate directory, remove both check-only flags and keep the same device, shapes and scope. A check-only case remains a check even when other cases have timings.

When developing against a specific checkout, install it with `python -m pip install -e ../intentdsl` and pass `--intent-root ../intentdsl`. A mismatch between the imported package and that checkout is an environment error. For a native library build, set `INTENTDSL_LIBRARY` to that build's shared library.

[Environment examples](../examples/environments/) · [Detailed study protocols](artifact-suites.md) · [Optional platform configuration](operations.md)

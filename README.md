# IntentBench

**English** · [简体中文](README.zh-CN.md)　·　[Wiki](https://tianchen-ai.github.io/intentbench/wiki/)　·　[Examples](examples/README.md)　·　[PyPI](https://pypi.org/project/intentbench/)　·　[IntentDSL](https://github.com/Tianchen-ai/intentdsl)

**Compare complete tensor operators.** Define a case, its inputs and an independent reference. IntentBench validates every output, runs matched measurements and writes a report you can read offline.

## Quick start

```sh
python -m pip install intentbench
intentbench list --kind suites --json
intentbench run --suite artifact --model x86 --target mojo --plan
```

Python 3.10+ and NumPy are enough to explore the catalog. The plan prints the selected trials without executing a kernel. To run a CPU example, clone this repository and work from its root.

```sh
python examples/first_run.py --output output/first
intentbench run examples/custom.py:bench --impl mine --case small \
  --device cpu --scope host_call --timing host --warmup 3 --samples 15 \
  --output output/timed
```

Open `output/timed/report.html`. The example changes a matrix and its state in place. Its reference computes the two expected outputs independently. [Read the workload](examples/custom.py) or [add your implementation](docs/README.md).

## From a correctness check to a comparison

| Goal | Entry point |
| --- | --- |
| Check a new implementation on CPU | [NumPy](examples/custom.py) · `--check-only` |
| Add a GPU implementation to a registered operator | [Softmax](examples/custom_softmax.py) |
| Compare on a supported machine | [Device profiles](docs/artifact-suites.md) · [Runtime options](docs/operations.md) |
| Read the experimental design | [Projection](docs/projection-transfer.md) · [Packed sequences](docs/packed-state-study.md) · [Delayed reset](docs/synaptic-transfer.md) |

Install `intentbench[compiler]` for IntentDSL bindings. Hardware measurements need the target SDKs and reference libraries. The reference and compiler are independent participants.

## Reading a performance result

Each figure shows eight operators and the geometric mean over the **whole** reference set. Gray marks the handwritten reference at 1. Blue and red show the generated Triton and cuTile programs. The speedup is reference time divided by generated time. Higher is faster.

**44 Triton references.** On H100, split-K paged attention reaches 4.13× with Triton output and 3.84× with cuTile output.

![Eight Triton reference workloads and the 44-task geometric mean](docs/assets/gpu.png)

**32 cuTile references.** Dense attention falls below parity on the 5090 D for both generated targets and exceeds it on H100.

![Eight cuTile reference workloads and the 32-task geometric mean](docs/assets/cutile.png)

Across two devices and two targets these groups give 304 comparisons. [Shapes and individual timings](docs/assets/gpu-cases.csv) · [Grouped results](docs/assets/gpu.csv) · [FlashInfer and schedule interactions](docs/README.md) · [Apache 2.0](LICENSE) · [Third-party software](THIRD_PARTY.md)

## Results across eight families

The [204-case suite](results/operators/README.md) covers 24 programs and 51 program and target combinations. Each combination has three timed sizes and a separate tail check. The table uses 153 same-run pairs. The other 51 cases test correctness only.

| Family | Timed pairs | At least parity | Minimum | Geometric mean |
| --- | ---: | ---: | ---: | ---: |
| Pointwise and reductions | 21 | 20 | 0.992× | 1.468× |
| Matrix products and quantization | 21 | 19 | 0.961× | 1.353× |
| Attention and streaming | 18 | 18 | 1.065× | 2.887× |
| Normalization | 21 | 21 | 1.035× | 1.635× |
| Multi-step recurrence | 18 | 17 | 0.988× | 2.943× |
| Indexing and scatter | 18 | 17 | 0.923× | 2.059× |
| Sparse and irregular | 18 | 18 | 1.026× | 1.917× |
| Multi-kernel programs | 18 | 17 | 0.996× | 2.264× |

From a checkout, run `python tools/summarize_operators.py` to reproduce this table using the Python standard library. The [per-case CSV](results/operators/suite.csv) includes the registered workload, input parameters, target and reference.

## CPU, RISC-V and accelerator programs

![Complete operators on CPU and MLU](docs/assets/processors.png)

The reference groups are independent. Xeon compares with PyTorch, authored Mojo and Modular/MAX. K1 has six GGML comparisons. Six of the thirteen validated MLU370 cases have a paired library measurement. See [measurement methods](docs/methods.md).

## Further reading

[First run](docs/start.md) · [Runtime and devices](docs/targets.md) · [Reference sources](src/intentbench/references/) · [Contributing](CONTRIBUTING.md) · [Release notes](CHANGELOG.md)

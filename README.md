# IntentBench

**English** · [简体中文](README.zh-CN.md)　·　[Handbook](https://tianchen-ai.github.io/intentbench/)　·　[Examples](examples/README.md)　·　[PyPI](https://pypi.org/project/intentbench/)　·　[IntentDSL](https://github.com/Tianchen-ai/intentdsl)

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

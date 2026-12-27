# IntentBench examples

**English** · [简体中文](README.zh-CN.md) · [Handbook](../docs/README.md) · [Home](../README.md)

Install `intentbench` and run from the repository root. Choose a fresh output directory for each run.

```sh
python examples/first_run.py --output output/first
intentbench run examples/center.py:bench --device cpu --impl mean,sum --check-only --output output/check
```

- [first_run.py](first_run.py) invokes the installed CLI to check one example.
- [custom.py](custom.py) defines in-place updates and an independent two-output reference.
- [center.py](center.py) compares two implementations on ordinary and tail shapes. Follow the paired run in the handbook.
- [custom_softmax.py](custom_softmax.py) adds a mutable GPU implementation to an existing workload. This example requires PyTorch and a CUDA device.

The [device profiles](../docs/artifact-suites.md) list the target toolchains. A plan can be printed on any host.

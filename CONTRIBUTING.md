# Contributing to IntentBench

**English** · [简体中文](CONTRIBUTING.zh-CN.md) · [First run](docs/start.md)

1. Start with [centering](examples/center.py) or the [stateful example](examples/custom.py). Specify input generation, output order, element types, writes and an independent answer.
2. Check the existing [workloads](src/intentbench/workloads/) and [reference programs](src/intentbench/references/) before registering another implementation. Use identical shapes and inputs within a pair. Load optional SDKs only when preparing a specific participant.
3. Check an ordinary case and a tail. Inspect the reference, device, timer and call boundary on the result row before measuring a larger matrix.
4. Keep tests of workloads, timing, references and reports in this repository. Compiler legality, source emission and runtime binding belong with IntentDSL.

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests/test_catalog.py tests/test_checkout.py
python -m pytest -q tests
```

The native CPU reference in `tests/test_synaptic_transfer.py` uses C++17 and OpenMP. It invokes `c++` unless `CXX` is set. If your shell selects Clang, install its matching OpenMP runtime or use `CXX=g++ python -m pytest -q tests` with GCC and libgomp.

[Checkout tests](tests/test_checkout.py) cover source selection. [Study configurations](tests/test_study_configurations.py) check the work and settings in each intervention. [Engine tests](tests/test_engine.py) exercise reference selection and output behavior. Some checks require additional hardware or toolchains.

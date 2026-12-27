# IntentBench

Define inputs, outputs and an independent reference for a complete operator. Compare implementations under the same numerical and timing conditions. The CLI and Python API support workload discovery, validation, paired measurements and offline reports.

[Handbook](https://github.com/Tianchen-ai/intentbench/tree/main/docs) · [Examples](https://github.com/Tianchen-ai/intentbench/tree/main/examples) · [中文](https://github.com/Tianchen-ai/intentbench/blob/main/README.zh-CN.md)

```sh
python -m pip install intentbench
intentbench list --kind suites
```

Catalog discovery needs no device. Install `intentbench[compiler]` to use [IntentDSL](https://github.com/Tianchen-ai/intentdsl). A hardware run additionally needs the runtime for the selected device and its reference implementation. See the [quick start](https://github.com/Tianchen-ai/intentbench#quick-start) for a NumPy example.

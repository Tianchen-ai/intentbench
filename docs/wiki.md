---
layout: default
lang: en
title: IntentBench documentation
permalink: /wiki/
---
# IntentBench Wiki

[English](https://tianchen-ai.github.io/intentbench/wiki/) · [简体中文](https://tianchen-ai.github.io/intentbench/zh/wiki/) · [GitHub](https://github.com/Tianchen-ai/intentbench) · [PyPI](https://pypi.org/project/intentbench/)

Start with what the call returns, then choose the work to time. The first example needs only NumPy. The recorded comparisons can be read without a target toolchain.

| Chapter | What you will do |
| --- | --- |
| [1. First run](https://tianchen-ai.github.io/intentbench/wiki/start/) | Check an in-place operation and read a paired host report. |
| [2. Handbook](https://tianchen-ai.github.io/intentbench/) | Define cases, an oracle and two implementations in Python. |
| [3. Device setup](https://tianchen-ai.github.io/intentbench/wiki/targets/) | Select a host profile, its SDKs and a compatible reference. |
| [4. Measurement](https://tianchen-ai.github.io/intentbench/wiki/methods/) | Interpret the call boundary, paired ratios, startup costs and interactions. |
| [5. Extension](https://tianchen-ai.github.io/intentbench/wiki/extension/) | Add a reference to an existing workload or register a new family. |

## First commands

```sh
python -m pip install intentbench
intentbench list --kind suites
intentbench run --suite artifact --model x86 --target mojo --plan
```

[Example directory](https://github.com/Tianchen-ai/intentbench/blob/main/examples/README.md) · [Contributing](https://github.com/Tianchen-ai/intentbench/blob/main/CONTRIBUTING.md) · [Releases](https://github.com/Tianchen-ai/intentbench/blob/main/CHANGELOG.md)

![Generated code against Triton references](https://tianchen-ai.github.io/intentbench/assets/gpu.png)

[Eight operator families and data](https://github.com/Tianchen-ai/intentbench/blob/main/results/operators/README.md)

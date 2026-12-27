---
layout: default
lang: zh
title: IntentBench 中文使用手册
permalink: /zh/wiki/
---
# IntentBench 使用手册

[English](https://tianchen-ai.github.io/intentbench/wiki/) · [简体中文](https://tianchen-ai.github.io/intentbench/zh/wiki/) · [GitHub](https://github.com/Tianchen-ai/intentbench) · [PyPI](https://pypi.org/project/intentbench/)

先检查算法返回了什么，再确定哪部分工作需要计时。可以只用 NumPy 完成第一个例子，或直接阅读已保存的数据。

| 章节 | 读完后可以做什么 |
| --- | --- |
| [1. 首次运行](https://tianchen-ai.github.io/intentbench/zh/wiki/start/) | 核对原地操作，阅读一次完整的宿主调用比较。 |
| [2. 评测指南](https://tianchen-ai.github.io/intentbench/zh/) | 从 Python 定义输入、独立参考与两路实现。 |
| [3. 设备配置](https://tianchen-ai.github.io/intentbench/zh/wiki/targets/) | 选择机器、工具链与对手，按工作负载筛选。 |
| [4. 计时和归因](https://tianchen-ai.github.io/intentbench/zh/wiki/methods/) | 理解测量边界、配对统计、首次费用及交互效应。 |
| [5. 接入新程序](https://tianchen-ai.github.io/intentbench/zh/wiki/extension/) | 向已有算子接入参考实现，或注册新的算法族。 |

## 第一次运行

```sh
python -m pip install intentbench
intentbench list --kind suites
intentbench run --suite artifact --model x86 --target mojo --plan
```

[全部示例](https://github.com/Tianchen-ai/intentbench/blob/main/examples/README.zh-CN.md) · [贡献指南](https://github.com/Tianchen-ai/intentbench/blob/main/CONTRIBUTING.zh-CN.md) · [版本说明](https://github.com/Tianchen-ai/intentbench/blob/main/CHANGELOG.md)

![手写 Triton 对照](https://tianchen-ai.github.io/intentbench/assets/gpu.png)

[八类程序及原始数据](https://github.com/Tianchen-ai/intentbench/blob/main/results/operators/README.zh-CN.md)

# 增加对手或工作负载

[English](extension.md) · **简体中文** · [手册](README.zh-CN.md) · [本地运行](start.zh-CN.md)

## 复用已有调用

用 `intentbench list --kind workloads` 查询名称。保留已定义的输入、调用签名、可见副作用和数值策略，接入新的实现。[custom_softmax.py](../examples/custom_softmax.py)演示了 GPU 行归约。

准备阶段可以加载模块、分配工作区。每次调用必需的操作必须计入时延。如果每次调用都需要布局转换，就要一并计时。对于原地操作，按工作负载定义重置或重建状态。

## 定义一个新问题

[center.py](../examples/center.py)是独立的最小例子。先选择一个小尺寸，再增加非整块输入。让 `inputs(case, seed)` 在固定种子下生成确定的输入。由 `oracle(case, values)` 返回预期输出。独立写出的高精度计算可以定位两个实现同时犯下的错误。

[custom.py](../examples/custom.py)声明了可变实现。独立参考给出两个输出及其浮点比较方式。假设实现算对了矩阵但写回了旧状态，只比较矩阵就会得到错误的通过结论。

## 各层职责

| 文件 | 负责内容 |
| --- | --- |
| [注册表](../src/intentbench/registry.py) | 查找并按需构建工作负载。 |
| [工作负载](../src/intentbench/workloads/) | 输入、形状与结果语义。 |
| [实现提供者](../src/intentbench/providers/) | 独立候选及其适用的输入范围。 |
| [参考源码](../src/intentbench/references/) | 第三方程序和对应授权。 |
| [测量运行器](../src/intentbench/harness/) | 计时、缓存和配对范围。 |

测试方式见[贡献指南](../CONTRIBUTING.zh-CN.md)，绑定的另一侧参见[编译器手册](https://tianchen-ai.github.io/intentdsl/zh/wiki/)。

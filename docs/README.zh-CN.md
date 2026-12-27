# IntentBench 使用手册

[English](README.md) · **简体中文**　·　[主页](../README.zh-CN.md)　·　[示例](../examples/README.zh-CN.md)　·　[在线阅读](https://tianchen-ai.github.io/intentbench/zh/)

工作负载规定计算内容，参测实现提供执行方式。独立参考函数判定正确性，性能基线提供加速比的分子。这两者可以是不同的程序。

[首次调用](start.zh-CN.md) · [设备与依赖](targets.zh-CN.md) · [计时与归因](methods.zh-CN.md) · [数据与示例](../results/operators/README.zh-CN.md) · [开发指南](../CONTRIBUTING.zh-CN.md)

## 01  先看实验计划

```sh
python -m pip install intentbench
intentbench list --kind workloads --json
intentbench run --suite artifact --model x86 --target mojo --plan
intentbench run --suite artifact --model H100 --target triton --plan
```

这里只需要 Python 3.10 及以上版本和 NumPy。实验计划列出用例、种子、实现和比较对象。同一主机可以只选一个目标。要跑 IntentDSL 程序可安装 `intentbench[compiler]`。各参测实现还需要相应的硬件和工具链。

| 套件 | 用途 |
| --- | --- |
| `artifact` | 当前环境能否运行有代表性的注册用例？ |
| `historical` | 在各自的实验协议下，论文工作负载表现如何？ |
| `product` | 产品支持的算法族在规则和带尾部的输入上是否正确？ |
| `revision` | 泛化、语义边界、优化归因与配置选择如何表现？ |

## 02  编写工作负载

把下面的代码存为 `center.py`。两个实现采用相同输入约定。用原输入和更高精度独立计算参考值。小尺寸与非整齐尺寸检查同一规则的不同边界。

```python
import numpy as np
from intentbench import Case, Workload, callable_implementation

def inputs(case, seed):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(4, case.parameters["width"])).astype("float32"),)

def center(x):
    return x - x.mean(axis=1, keepdims=True)

def other(x):
    return x - x.sum(axis=1, keepdims=True) / np.float32(x.shape[1])

def reference(case, values):
    x = values[0].astype("float64")
    return (x - x.mean(axis=1, keepdims=True)).astype("float32")

bench = Workload(
    "center", [Case("small", {"width": 32}), Case("tail", {"width": 119})],
    inputs=inputs, oracle=reference, family="reduction",
    implementations={"mean": callable_implementation("mean", center),
                     "sum": callable_implementation("sum", other)},
)
```

可以从仓库根目录使用随附的[示例](../examples/center.py)。先检查数值，计时另用一个输出目录。

```sh
intentbench run examples/center.py:bench --impl mean,sum --device cpu \
  --check-only --output output/check
intentbench run examples/center.py:bench --impl mean,sum --baseline mean \
  --case tail --device cpu --scope host_call --timing host \
  --paired-rounds 6 --warmup 3 --samples 15 --output output/paired
```

这里的两个操作都很小，适合学习如何看报告。计时包括 Python 和 NumPy 调度。对于会修改输入的实现，设置 `mutable=True`，并让输出约定覆盖所有改动。[状态示例](../examples/custom.py)同时返回矩阵与更新状态。

## 03  阅读运行目录

| 文件 | 阅读重点 |
| --- | --- |
| `report.html` | 先看正确性结论和实际配对的用例。 |
| `results.csv` | 按工作负载、输入、实现和计时范围筛选后再分组。 |
| `results.json` | 查看单次测量、配对轮次、输出检查、缓存策略和环境。 |
| `worker.log` | 准备或执行失败时从这里追溯原因。 |

只做正确性检查时没有时延。缺失 SDK 属于环境问题。编译成功后仍需比较输出。若波动较大，先看原始轮次、同步和争用提示，再解释微小收益。

## 04  选择计时边界

用 `host_call` 计入调用方可见的调度开销。用 `operator` 和已注册定时器测量完整设备算子。所有必需的内核、变换和合并都应计入。编译与试选配置的成本单独统计。只有当各实现都能在图内重放完整工作时才使用 CUDA Graph。

配对实验按协议用基线时延除以参测实现时延。比值大于 1 表示参测实现更快。固定可比任务后对比值取几何平均。[库对照](assets/table5.csv)为每个目标分别配对参考测量。

下表以 FlashInfer 0.7.0.post1 为参考。两张卡各有五个任务，两侧的同行未必对应同一任务。每个目标分别与自己的参考计时配对，取三轮时延的中位数后求比值。

| RTX 5090 D | Triton | cuTile | H100 | Triton | cuTile |
| :--- | ---: | ---: | :--- | ---: | ---: |
| RMSNorm | 0.98 | 0.98 | RMSNorm | 0.97 | 0.98 |
| SiLU × Mul | 1.04 | 1.05 | LayerNorm | 1.83 | 1.78 |
| Causal attn. (FA2) | 0.99 | 1.04 | Causal attn. (FA3) | 0.88 | 0.89 |
| Causal GQA (FA2) | 1.06 | 1.02 | Causal GQA (FA3) | 0.84 | 0.82 |
| MoE projection | 1.54 | 1.44 | Paged decode | 1.47 | 1.35 |

## 05  运行硬件配置

```sh
intentbench run --suite artifact --model x86 --target mojo \
  --device cpu --threads 8 --check-only --check-reference --output output/x86
intentbench artifact rebuild output/x86 --output output/tables
```

这个示例依赖配置好的 CPU 主机和注册参考实现。依据[配置表](artifact-suites.md)同时替换设备型号和目标。可选标签包括 `H100`、`RTX 5090D`、`x86`、`K1`、`RISC-V` 与 `MLU370`。原生环境要求见[运行说明](operations.md)。仅检查正确性的结果无法生成性能结论。

在编译器源码检出目录上测试时，先用 `python -m pip install -e ../intentdsl` 安装对应源码。给 `run` 加上 `--intent-root ../intentdsl` 可检查导入的模块与示例是否来自所选检出目录。该选项不会修改 Python 的导入路径。

## 06  分开考察两项编译决策

外层组织和局部实现各有两种选择。按行排列四个时延 A、B、C、D。A/B 与 C/D 分别测得两种外层组织下的局部收益，两者之比 (C/D)/(A/B) 表示交互。在 [Q4_K 示例](assets/interactions.csv)中，两项局部收益分别是 3.047× 与 2.099×。交互小于 1 表明第二种组织下局部改动的边际收益较小。

下表给出三个例子。Q4_K 的外围变量为输出列数，局部变量为累加顺序。因果 Attention 的外围变量为完整或剪枝后的循环范围，局部变量为流水深度。

| 目标 | 实验 | A | B | C | D | A/B | C/D | 交互 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RVV C | Q4_K partial sums | 24.5474 | 8.0010 | 28.8702 | 13.7436 | 3.047 | 2.099 | 0.689 |
| Triton | Causal pipeline | 4.6392 | 4.4345 | 2.1057 | 1.8937 | 1.040 | 1.122 | 1.079 |
| cuTile | Causal pipeline | 3.6870 | 3.7255 | 1.6098 | 1.6439 | 0.999 | 0.979 | 0.980 |

A 到 D 是各配置时延中位数，单位为毫秒。右侧三列使用同一轮的时延比值后取几何平均。直接相除两列中位数可能得到不同的结果。

估计区间时以完整配对轮次为单位。结合实际工作量、生成代码和资源使用来判断。如果两个开关生成相同操作，便无法分辨目标效应。

[设备配置](artifact-suites.md) · [评测设计](bench.md) · [矩阵与窗口迁移](projection-transfer.md) · [打包状态传递](packed-state-study.md) · [IntentDSL](https://github.com/Tianchen-ai/intentdsl)

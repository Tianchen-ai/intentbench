# IntentBench

[English](README.md) · **简体中文**　·　[中文 Wiki](https://tianchen-ai.github.io/intentbench/zh/wiki/)　·　[示例](examples/README.zh-CN.md)　·　[PyPI](https://pypi.org/project/intentbench/)　·　[IntentDSL](https://github.com/Tianchen-ai/intentdsl)

**比较完整张量算子。** 定义用例、输入和独立参考实现。IntentBench 检查每一项输出，执行配对测量，并写出可离线阅读的报告。

## 快速上手

```sh
python -m pip install intentbench
intentbench list --kind suites --json
intentbench run --suite artifact --model x86 --target mojo --plan
```

浏览目录只需 Python 3.10 及以上版本和 NumPy。计划命令只列出所选实验。要跑一个 CPU 示例，克隆本仓库后在根目录执行下列命令。

```sh
python examples/first_run.py --output output/first
intentbench run examples/custom.py:bench --impl mine --case small \
  --device cpu --scope host_call --timing host --warmup 3 --samples 15 \
  --output output/timed
```

打开 `output/timed/report.html`。示例原位修改矩阵和状态，参考函数独立计算两个期望输出。可以[阅读工作负载](examples/custom.py)或[添加自己的实现](docs/README.zh-CN.md)。

## 从正确性检查到性能比较

| 目标 | 入口 |
| --- | --- |
| 在 CPU 上检查新实现 | [NumPy](examples/custom.py) · `--check-only` |
| 为已有算子加入 GPU 实现 | [Softmax](examples/custom_softmax.py) |
| 按硬件选择实验 | [设备说明](docs/artifact-suites.md) · [运行选项](docs/operations.md) |
| 理解实验设计 | [矩阵与窗口](docs/projection-transfer.md) · [打包序列](docs/packed-state-study.md) · [延迟复位](docs/synaptic-transfer.md) |

安装 `intentbench[compiler]` 即可使用 IntentDSL 接口。真机测量还需要对应的工具链和参考库。编译器和参考实现分别接入评测。

## 怎样阅读一项性能结果

两张图使用不同的手写参考程序。每张图展示八个算子，并在右下角给出该组**全部**算子的几何平均。灰色为参考值 1，蓝色和红色分别表示 IntentDSL 生成的 Triton 和 cuTile。读数为参考时延除以生成程序时延，越高越快。

**以 44 个手写 Triton 程序为基线。** 例如分块分页解码在 H100 上的两项加速比分别为 4.13× 和 3.84×。

![与 Triton 对照的八个算子和全组均值](docs/assets/gpu.png)

**以 32 个手写 cuTile 程序为基线。** 例如稠密 Attention 在 5090 D 上两项均低于 1，在 H100 上则均高于 1。

![与 cuTile 对照的八个算子和全组均值](docs/assets/cutile.png)

两组在两张卡、两个目标上共形成 304 项比较。[逐项时延和形状](docs/assets/gpu-cases.csv) · [分组数据](docs/assets/gpu.csv) · [FlashInfer 对照与交互效应](docs/README.zh-CN.md) · [Apache 2.0](LICENSE) · [第三方声明](THIRD_PARTY.md)

## 八类程序的结果

[204 项算子套件](results/operators/README.zh-CN.md)覆盖 24 个程序和 51 个程序与目标组合。每种组合给出三个计时尺寸和一个仅核对尾部的尺寸。下表的 153 个比值均使用同轮参考。51 个尾部不参与速度统计。

| 算法族 | 配对计时 | 至少持平 | 最低加速比 | 几何平均 |
| --- | ---: | ---: | ---: | ---: |
| 逐元素与归约 | 21 | 20 | 0.992× | 1.468× |
| 矩阵乘与量化 | 21 | 19 | 0.961× | 1.353× |
| Attention 与流式计算 | 18 | 18 | 1.065× | 2.887× |
| 归一化 | 21 | 21 | 1.035× | 1.635× |
| 多步递推 | 18 | 17 | 0.988× | 2.943× |
| 索引与散射 | 18 | 17 | 0.923× | 2.059× |
| 稀疏与不规则计算 | 18 | 18 | 1.026× | 1.917× |
| 多内核程序 | 18 | 17 | 0.996× | 2.264× |

从仓库根目录运行 `python tools/summarize_operators.py` 即可用标准库复算。输入形状、注册名称、目标和对手都写在[逐项 CSV](results/operators/suite.csv) 中。

## CPU、RISC-V 与专用加速器

![CPU 与 MLU 的完整算子比较](docs/assets/processors.png)

图中各组对手不同。Xeon 单独比较 PyTorch、手写 Mojo 和 Modular/MAX。K1 的六项用 GGML。MLU370 的 13 项验数中有 6 项匹配库时延。见[测量方法与适用范围](docs/methods.zh-CN.md)。

## 继续阅读

[入门](docs/start.zh-CN.md) · [运行时与设备](docs/targets.zh-CN.md) · [参考实现](src/intentbench/references/) · [贡献指南](CONTRIBUTING.zh-CN.md) · [版本说明](CHANGELOG.md)

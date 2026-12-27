# IntentBench

[English](README.md) · **简体中文**　·　[使用手册](https://tianchen-ai.github.io/intentbench/zh/)　·　[示例](examples/README.zh-CN.md)　·　[PyPI](https://pypi.org/project/intentbench/)　·　[IntentDSL](https://github.com/Tianchen-ai/intentdsl)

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

左侧标签给出设备与参考语料。两种颜色分别表示同一批输入在两个生成目标上的表现。每根柱子为参考时延除以生成程序时延的几何平均。44 项与 32 项任务在两张卡、两个目标上共形成 304 项比较。

![算子比较](docs/assets/gpu.png)

[分组数据](docs/assets/gpu.csv) · [FlashInfer 同口径比较](docs/assets/flashinfer.png) · [四臂归因](docs/assets/interactions.png) · [Apache 2.0](LICENSE) · [第三方声明](THIRD_PARTY.md)

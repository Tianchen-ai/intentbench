# 在无加速卡的机器上首次运行

[English](start.md) · **简体中文** · [手册](README.zh-CN.md) · [例子](../examples/README.zh-CN.md)

## 查看计划

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install intentbench
intentbench list --kind suites --json
intentbench run --suite artifact --model x86 --target mojo --plan
```

只需 Python 3.10 或更新版本和 NumPy。计划给出工作负载、目标和对手，不加载 Mojo，也不产生时延结论。

## 一次调用有两个输出

从 IntentBench 仓库根目录执行。每次运行指定新的输出目录。

```sh
python examples/first_run.py --output output/first
intentbench run examples/center.py:bench --device cpu --impl mean,sum \
  --check-only --output output/center-check
```

[第一个工作负载](../examples/custom.py)原地修改一个矩阵和一个状态向量。独立参考从原始数值计算预期结果。查看报告中两个输出的判定。如果程序只更新矩阵却忘记更新状态，整次调用就应当失败。

[第二个工作负载](../examples/center.py)逐行减去均值。两个实现分别直接计算均值和先求和再除以长度。两者使用相同的独立参考。第二个输入宽为 119，与宽为 32 时的最后一组元素不同。

## 对完整的宿主调用计时

```sh
intentbench run examples/center.py:bench --device cpu --impl mean,sum \
  --baseline mean --case tail --scope host_call --timing host \
  --paired-rounds 6 --warmup 3 --samples 15 --output output/paired
```

打开 `output/paired/report.html`，再对照同目录中的 `results.csv` 和 `results.json`。这里选择 `mean` 为计时对手，速度比大于一表示 `sum` 更快。这个例子包含 Python 和 NumPy 的调用费用。

[手册](README.zh-CN.md)演示了怎样用 Python 定义工作负载。将其中一路改为编译器生成的实现之前，先选择[设备配置](targets.zh-CN.md)。

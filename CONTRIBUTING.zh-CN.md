# 参与 IntentBench 开发

[English](CONTRIBUTING.md) · **简体中文** · [首次运行](docs/start.zh-CN.md)

1. 从 [center.py](examples/center.py) 或[带状态的例子](examples/custom.py)开始。写出输入生成、输出顺序、数据类型、写回位置和独立的答案。
2. 注册实现前检查[工作负载](src/intentbench/workloads/)和[对手](src/intentbench/references/)。同一轮比较要使用相同形状和输入。可选 SDK 在准备具体实现时才加载。
3. 用一项常规输入和一项尾部输入检查正确性，再看输出行的设备、对手、计时器与调用范围。
4. 新增基准时把测量边界、参考和报告检查放在本仓库。编译器的 IR 合法性、源码发射和运行时绑定测试放在 IntentDSL。

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests/test_catalog.py tests/test_checkout.py
python -m pytest -q tests
```

[目录与装载](tests/test_checkout.py)检查配置选择，[实验对照](tests/test_study_configurations.py)检查各臂的工作量和设置，[运行器](tests/test_engine.py)检查参考选择与输出行为。个别测试需要特定设备或工具链。

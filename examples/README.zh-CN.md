# IntentBench 示例

[English](README.md) · **简体中文** · [手册](../docs/README.zh-CN.md) · [主页](../README.zh-CN.md)

安装 `intentbench` 后从仓库根目录运行，每次使用新输出目录。

```sh
python examples/first_run.py --output output/first
intentbench run examples/center.py:bench --device cpu --impl mean,sum --check-only --output output/check
```

- [first_run.py](first_run.py) 调用已安装的 CLI 检查一个用例。
- [custom.py](custom.py) 定义原位更新和独立的双输出参考实现。
- [center.py](center.py) 在规则和尾部形状上比较两个实现。手册给出了完整配对命令。
- [custom_softmax.py](custom_softmax.py) 为已有工作负载加入会修改输入的 GPU 实现，需要 PyTorch 和 CUDA 设备。

[设备配置](../docs/artifact-suites.md)列出了目标工具链。任意主机上均可查看计划。

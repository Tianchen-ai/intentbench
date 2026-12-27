# 选择设备与参考实现

[English](targets.md) · **简体中文** · [手册](README.zh-CN.md) · [例子](../examples/README.zh-CN.md)

在目标设备所在机器上运行。安装 `intentbench[compiler]` 可接入编译器。目标工具链负责编译一路实现，独立参考库提供另一路同功能实现。配对测量需要同时具备两者。

| 设备参数 | 目标参数 | 依赖 |
| --- | --- | --- |
| `H100` 或 `"RTX 5090D"` | `triton` 或 `cutile` | CUDA、匹配的 PyTorch 和内核工具链。直方图对照还需要 CUDA C++、CUB 和 Thrust。 |
| `x86` | `mojo` | CPU、Mojo、原生编译器与所需的 ATen。共享内存测试选择同一 NUMA 节点上的物理核心。 |
| `K1` | `rvv` | 单个支持向量扩展的 RISC-V 核、C 编译器和 GGML 的头文件及库。 |
| `RISC-V` | `rvv` | 128 位向量配置依赖额外的独立参考源码，测量集合与 K1 不同。 |
| `MLU370` | `bangc` | Neuware、CNCC、CNRT 和 torch-mlu。用到 CNNL 等库的对照项还需对应依赖。 |

## 执行前

```sh
intentbench run --suite artifact --model H100 --target triton --plan
intentbench run --suite product --select relu --target triton --device cuda:0 --plan
intentbench run --suite revision --family attribution --select q4_projection \
  --target mojo --device cpu --threads 8 --jobs 1 --seed 0 --plan
```

用 `--plan` 查看筛选结果，不调用硬件。程序与目标的组合由注册表明确指定。例如 ReLU 可以把 Triton 作为生成目标、cuTile 作为对手，而 Softmax 的这个套件选择 cuTile 对照 Triton。筛选了未登记的组合时不会得到试验项。

## 到目标机验数

```sh
intentbench run --suite artifact --model x86 --target mojo --device cpu \
  --threads 8 --check-only --check-reference --output output/check-x86
intentbench artifact rebuild output/check-x86 --output output/x86-tables
```

第二条命令汇总输出检查。测量时延时更换输出目录，去掉两个检查选项，并保留设备、形状和测量范围。只用于验数的输入仍然只查正确性。

开发时可用 `python -m pip install -e ../intentdsl` 安装指定工作树，再传入 `--intent-root ../intentdsl`。实际导入的包必须对应这一目录。如果动态库单独构建，用 `INTENTDSL_LIBRARY` 指定其文件位置。

[环境示例](../examples/environments/) · [实验协议](artifact-suites.md) · [可选运行配置](operations.md)

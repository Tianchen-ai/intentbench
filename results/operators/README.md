# Complete operators and comparisons

**English** · [简体中文](README.zh-CN.md) · [Handbook](../../docs/README.md) · [Home](../../README.md)

## Eight families and 24 programs

The [case table](suite.csv) covers 51 program and target combinations. Each has three timed sizes and one irregular correctness input. There are 153 timed pairs and 51 checks, for 204 cases. The `parameters` column records the input dimensions or counts from the workload definition. Both latency columns are in milliseconds. Checks have empty timing cells.

| Family | Timed pairs | At least parity | Minimum | Geometric mean |
| --- | ---: | ---: | ---: | ---: |
| Pointwise and reductions | 21 | 20 | 0.992× | 1.468× |
| Matrix products and quantization | 21 | 19 | 0.961× | 1.353× |
| Attention and streaming | 18 | 18 | 1.065× | 2.887× |
| Normalization | 21 | 21 | 1.035× | 1.635× |
| Multi-step recurrence | 18 | 17 | 0.988× | 2.943× |
| Indexing and scatter | 18 | 17 | 0.923× | 2.059× |
| Sparse and irregular | 18 | 18 | 1.026× | 1.917× |
| Multi-kernel programs | 18 | 17 | 0.996× | 2.264× |

Each ratio divides the reference time by the candidate time from the same comparison. The [registration](../../src/intentbench/studies/product.py) defines the reference for a workload and target. All timed pairs in a family have equal weight. Families differ in device and reference coverage, so the rows should not be used to rank languages.

```sh
python tools/summarize_operators.py
intentbench run --suite product --select relu --target triton --device cuda:0 --plan
```

The first command checks the inputs and summarizes the records offline. The second prints a hardware plan. To execute it on a configured machine, supply a new `--output` directory in place of `--plan`. Keep the original files separate from the new run.

## Fixed reference corpora

| Comparison | Observations and conventions |
| --- | --- |
| GPU | [304 comparisons](gpu.csv) come from 44 Triton and 32 cuTile tasks, each with both generated targets on two GPUs. |
| CPU | The [x86 record](cpu.csv) has separate PyTorch, authored Mojo and Modular/MAX groups. [K1](riscv.csv) is compared with GGML. |
| MLU | [Thirteen cases](mlu.csv) include six comparable library times. The source field `ratio` is generated time divided by reference time. The speedup plot uses `source_p50_ms / generated_p50_ms`. |
| Processor groups | [Group table](processor-groups.csv) gives counts, ranges and geometric means. |
| Compiler switches | [22 pairs](switches.csv) divide disabled by enabled time. See the [four-arm comparison](../../docs/README.md) for interactions. |
| Target selection | [Target preference](target-preference.csv) is cuTile time divided by Triton time. A ratio above one favors Triton. |

The reference corpora and the 204-case suite have different populations. Match the shape, outputs, precision and comparison program before interpreting two timings with similar task names.

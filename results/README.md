# Results

[Complete operators](operators/README.md) · [中文说明](operators/README.zh-CN.md) · [Methods](../docs/methods.md)

The [operator suite](operators/suite.csv) contains the input parameters and outcomes for all eight families. Run `python tools/summarize_operators.py` from the repository root. The [GPU table](operators/gpu.csv) and [processor groups](operators/processor-groups.csv) give the separate fixed-corpus comparisons.

The files under `v0.6/` support an older reference catalog and its scoreboard reader. In that catalog, `weft` identifies a specific x86 implementation. `rvv` in the operator suite denotes RISC-V vector C. The two identifiers do not refer to the same hardware or the same experiment.

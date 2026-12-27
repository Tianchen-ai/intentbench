# Read a comparison

**English** · [简体中文](methods.zh-CN.md) · [Handbook](README.md) · [Data](../results/operators/README.md)

## Fix the unit of work

Count one complete call, including every required stage. Paged attention includes the merge of partitions. An indexed accumulation includes initialization if the contract starts at zero. A nonzero input state requires the actual prior state. For an in-place operation, compare the required buffer identity as well as its contents.

An oracle specifies the answer. A timing reference supplies the numerator of a speedup. They can differ. A double-precision host implementation may be the best way to validate a GPU reduction even though a tuned device kernel is the appropriate speed reference.

## Keep three time scales separate

| Quantity | What is included |
| --- | --- |
| Cold first use | Constructing the plan, native compilation and any search for this binding |
| Cached first use | Starting a call in a new process with a previously compiled choice |
| Steady call | Invoking the prepared operator according to the timing scope |

A 20 µs kernel with 200 ms of extra preparation pays off over a 25 µs alternative after 40,000 additional calls. This is an arithmetic example. A measured payback requires a repeatable saving on fresh paired observations. A cache miss is a new cost.

## Compare ratios

For a matched pair, reference time divided by candidate time gives speedup. Report the timer and the pairing rule. A ratio of medians and a geometric mean of within-round ratios are generally different statistics. Keep the participants of each round together when resampling.

For two decisions, write the four complete calls as follows.

| Outer decision | Local choice 1 | Local choice 2 |
| --- | ---: | ---: |
| First schedule | A | B |
| Second schedule | C | D |

The effect of the local change is A/B under the first schedule and C/D under the second. Their ratio (C/D)/(A/B) captures interaction. In a [Q4_K comparison](assets/interactions.csv) on K1 the two estimates are 3.047× and 2.099×. The short tree helps both settings and helps one column more than four. For causal attention on H100, changing Triton pipeline depth gives 1.040× and 1.122× under the two loop bounds.

![Paired switches on five targets](assets/mechanisms.png)

The figure shows [single switches](../results/operators/switches.csv). Its GPU pruning comparison fixes the tile at 128 × 64. The separate four-arm pipeline comparison fixes 128 × 128. A change of tile, precision or decomposition changes the question.

[Full protocols](artifact-suites.md) · [Independent program pairs](../results/operators/README.md) · [Write a workload](README.md)

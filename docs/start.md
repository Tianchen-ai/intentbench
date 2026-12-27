# First run without an accelerator

**English** · [简体中文](start.zh-CN.md) · [Handbook](README.md) · [Examples](../examples/README.md)

## Inspect a plan

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install intentbench
intentbench list --kind suites --json
intentbench run --suite artifact --model x86 --target mojo --plan
```

Python 3.10+ and NumPy suffice. A plan tells you which workload, target and comparison program would run. It does not require Mojo and cannot produce a latency.

## Compare both outputs of one call

Run the following commands from an IntentBench checkout. Use a fresh output directory on each invocation.

```sh
python examples/first_run.py --output output/first
intentbench run examples/center.py:bench --device cpu --impl mean,sum \
  --check-only --output output/center-check
```

[The first workload](../examples/custom.py) changes a matrix and a state vector. The oracle receives the original values. Read both output checks in the report. A result that returns a correct matrix while forgetting to update state must fail.

[The second workload](../examples/center.py) subtracts the row mean. The two implementations compute the mean directly or by dividing a sum. Both use the same independent reference. One input has width 119. This exercises a different final group of elements from a width of 32.

## Time the complete host call

```sh
intentbench run examples/center.py:bench --device cpu --impl mean,sum \
  --baseline mean --case tail --scope host_call --timing host \
  --paired-rounds 6 --warmup 3 --samples 15 --output output/paired
```

Open `output/paired/report.html`, then compare it with `results.csv` and `results.json` in the same directory. The selected reference is `mean`. A ratio above one favors `sum`. This example includes NumPy and Python dispatch and should be interpreted as host-call timing.

The [handbook](README.md) shows how to define the workload in Python. Choose a [device profile](targets.md) before substituting a compiled implementation for either participant.

# Benchmark organization

IntentBench is independent from the compiler. Workloads define shapes and semantic families. Reference providers implement comparison systems. The Intent product is discovered from the compiler's public exit manifest.

A formal run follows this order:

1. construct deterministic inputs
2. run the declared correctness oracle
3. verify output tolerances and special-value behavior
4. record the compiler version, selected exit and generated source
5. measure the selected timing scope with the declared cache and synchronization policy
6. write raw samples, summaries, and provenance

The same workload and case are used for every implementation in a comparison. Check-only and timing artifacts remain in the run directory. Historical tables in `results/` are preserved with their source protocol. New measurements are written to a separate output root.

The public product exits are `intent:triton`, `intent:cutile`, `intent:mojo`, `intent:bangc`, and `intent:rvv`. The harness imports optional SDKs only while preparing an implementation, so catalog discovery remains independent of device software.

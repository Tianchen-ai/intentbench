# IntentBench artifact suites

Install IntentDSL and IntentBench in the execution environment. IntentDSL
supplies the compiler and examples. IntentBench supplies the workloads,
registered comparators and numerical oracles. An editable compiler checkout
can also be selected with `INTENT_ROOT` and `INTENTDSL_LIBRARY`.

## Suite boundaries

| Suite | Role | Shape policy |
| --- | --- | --- |
| `historical` | Re-measure paper workloads under their registered paper protocol | Registered paper cases only |
| `product` | Validate the eight algorithm families | Small, medium, large and a separate correctness-only tail |
| `revision` | Run the generalization, correctness, attribution, and tuning workloads | Registered revision cases and experiment-specific shape matrices |
| `artifact` | Execute representative registered trials after installation | Profile below, excluding held-out inputs |

Use `intentbench list --kind workloads` for the complete inventory. The
`inventory` entry in `list --kind suites` contains the same workload names.
Device suites `gpu`, `cpu`, `rvv`, `mlu`, and `all` are also available.

## Run an installed profile

Use the exact model label. The default profile includes each listed exit.
Select one with `--target`. A plan needs no accelerator.

| Model | Device | Exits | Representative cases |
|---|---|---|---|
| `H100` or `RTX 5090D` | `cuda:0` | triton, cutile | Fused softmax, ReLU or softmax, causal pipeline |
| `x86` | `cpu --threads 8` | mojo | ReLU, softmax, dual projection |
| `MLU370` | `mlu` | bangc | ReLU, matrix pipeline |
| `K1` | `cpu --threads 1` | rvv | GGML RMSNorm, weighted RMSNorm, prefix and dual projection |
| `RISC-V` | `cpu --threads 1` | rvv | Independent VLEN 128 linear attention, author decomposition and vector-width attribution |

The GPU, x86 and MLU profiles include Gated Delta, visible prefix checks and
the small softmax tuning case. Triton, Mojo and BANG C also check the deliberately
incorrect rescaling at 64 and 65 elements. Only the second input should expose
the defect. Detection requires the registered output count, coordinate and
values. The artifact keeps this evidence separate from normal numerical passes.

```bash
intentbench run --suite artifact --model H100 --target triton --plan
intentbench run --suite artifact --model H100 --target triton --device cuda:0 \
  --jobs 1 --check-only --check-reference --output verify-h100
```

Choose a new output directory per run. The manifest in `artifact.json` maps
the selected trials to separate `historical`, `product` and `revision` results.
For measured runs omit `--check-only` and `--check-reference` after reserving
the target. A check-only tuning case exercises the default choice. Enumeration
and independent evaluation only run when timing is enabled. Use `--env` to
specify one NUMA node with eight physical cores on x86, or one core on RISC-V.
K1 requires GGML headers and libraries. The VLEN 128 profile needs the
independent vector references described in the main guide.

## Measuring defaults before candidate search

Freeze the compiler, measurements, and target profiles first. Record each
default decision and its latency on the intended device before starting any
candidate measurements. For a rehearsal on a public case, run the following
commands from the same installed environment.

```bash
intentbench run --suite revision --family tuning --tier small --select softmax \\
  --device cpu --target mojo --threads 8 --jobs 1 --tuning-default-only --output defaults
intentbench run --suite revision --family tuning --tier small --select softmax \\
  --device cpu --target mojo --threads 8 --jobs 1 --tuning-defaults defaults --output evaluation
```

Use the same affinity and device profile in both commands. Keep the original
default directory intact, including the per-case worker results. The second
command reads the choices from the default report, includes the first and
default configurations, and enumerates at most eight legal configurations in
the registered order. It chooses the lowest median over two rounds, then
compares default, first and the winners in three new paired rounds. A change of
device, measurement context or default runtime decision invalidates the
comparison. Search warnings remain visible.

For a complete schedule (structure and launch), the default has a cap
of four configurations. This drops to two for CPU searches over thread
grains alone. Before timing the enumeration, form a subset with the
default's cap from the list of up to eight. Keep the first proposal
and the locked default. Divide the remaining indices in their original
order into as many groups as there are open slots, taking the last of
each group. With eight choices and the default second, this takes
zero-based indices 0, 1, 4 and 7. Each configuration is measured once
in the enumeration. The matched and expanded winners are chosen
only from their respective sets. Equal budgets refer to the number
of configurations allowed. The actual counts can differ. Both lists
intentionally retain the locked winner. This measures how much further
search can improve the chosen schedule. It cannot isolate the benefit
of ranking proposals with a cost model.

If the smaller search picks the first proposal or the full-search
winner, the corresponding fixed arm already measures it. Otherwise the
replay adds a fixed `@matched` arm, including when the default selected
that same choice. Only replay medians enter the latency ratios. In
`tuning.csv`, `matched_relative_latency` uses the matched winner and
`relative_latency` keeps the eight-slot comparison. The two checks use
the same 1.05 threshold. Earlier studies that measured only the larger
search retain only that result.

For the held-out study, select `--tier held_out` explicitly after the freeze.
Leave out `--select` to cover all five workloads per exit. Complete the
default phase on all four exits (Triton, cuTile, Mojo and BANG C) before
continuing any of them. The first invocation on this
tier always stops after the default unless given `--tuning-defaults`. Pass the
matching default directory for each exit. Give the evaluation aggregate to
the offline reader once. It includes the original default row. In `tuning.csv`,
`blind_ms` preserves its latency. The 1.05 criterion compares the default
and winner from the independent paired replay. A single legal choice or a
contended measurement contributes no success to that comparison.
The `same_runtime_decision` field compares the replayed structure, row
and native launch, excluding the automatic or forced selection mode.
Identical schedules retain their independently measured ratios and
the same 1.05 threshold. A blank field means the launch evidence is
incomplete. In a two-stage study the replayed first and winning arms
must also match their corresponding enumerated launches. The
`development` tier contains inputs already used for calibration.

### First call, cache reuse and amortization

Use the same operator shapes for three policies. The model policy has no
trial timing. The ordinary API selects a small number of complete
configurations. The expanded policy requests up to eight combinations.
The report gives both the number attempted and the number actually timed.
Use a fresh output directory per target.

```bash
python -m intentbench.studies.startup --target mojo --repeats 3 --output first-mojo
```

The default programs are Softmax, GEMM NT, online attention, grouped
attention and row entropy. Add a separate run with
`--program attention_statistics` to examine the four-output case.
Each repetition rotates policy order and starts an empty cache per
policy. A second process reuses it and verifies the schedule without new
MLIR compilation or search. The steady comparison independently replays
the chosen configurations in interleaved order. Imports, input generation
and reference computation precede the first-call timer.

Estimate the number of **additional** calls to recover the first-call
penalty. Pair policies by cold repetition and subtract interleaved round
medians within that repetition. Identical structures and native launches
(including the row ID) contribute zero savings. The raw timings are kept.
Report a payback only for at least three independent cold repetitions
with at least three paired rounds each, when the median saving in every
repetition exceeds the larger recorded timer resolution. Divide the median
extra first-call time by the median of these per-repetition savings and
round up, with zero for no first-call penalty. The report includes the
individual differences and a reason for every missing estimate. This is
a stability check, not a confidence interval. Time spent running a batch
of separate benchmark workers is reported separately from JIT costs.

## Equal-budget ranking controls

Use the same five programs and shapes as the first-use study. For example,

```bash
python -m intentbench.studies.ranking --target triton --output ranking-triton
```

First lower every legal top-level structure to obtain its launch rows.
The population consists of distinct (structure, row ID) pairs. All arms
share legality checks and dependent compiler decisions. Only the ranking
of the top-level pair is varied. The population census is outside timing.

- Compare the model choice without timing to the first legal pair and to
  single uniform draws. The first proposal is sensitive to registration
  order, so it is reported separately.
- Give the model-guided order and a uniform draw the same number of
  complete choices (four, two for CPU grain-only searches, or fewer
  when the population is exhausted). Both use the ordinary JIT trial
  procedure. Draw without replacement from sorted pair IDs using Python
  random seeds 2203, 6101 and 9119. The first member is the single draw.
  No winner is inserted into a control.
- Also report the public default, which can screen out additional choices,
  and an independent request for up to eight candidates. The latter is a
  wider budget, not an exhaustive optimum.

Validate every selected output, then replay each distinct executable choice
once in a five-round interleaved comparison. Identical choices share the same
observations. Per input, compare the geometric mean of the three uniform
latencies to the guided latency. Include each input once in group means.
The JSON keeps trial choices, samples, replay rounds and identities.
`intentbench.studies.ranking.summarize` recomputes the comparisons.
Use the separate startup protocol for compilation and amortization costs.

## Comparing normalization programs

Product Softmax on Mojo, cuTile and BANG C uses `softmax_row_scale`.
It forms a single FP32 reciprocal for each row and multiplies the weights by
it. The original `softmax` divides each weight by the row sum. Both use the
same peak, exponential, sum, output type and numerical check. Rounding the
reciprocal can change the low bit of the stored output.

The Revision study compares both programs directly. Its ratio is the time
for elementwise division divided by the time for row scaling. Attribute it
to the author expression. For example, run

```bash
intentbench run --suite revision --family generalization --select softmax_row_scale \
  --target mojo --device cpu --threads 8 --tier medium --output scale-pair
```

Historical programs and the tuning study keep their own definitions.

### Arithmetic permissions at a fixed launch

The following standalone study holds the FP16 8192 by 8192 Softmax
program, one-row partition, output allocation and GPU launch fixed. Run
both targets on SM90 and SM120. The input comes from a seeded host
generator so the number of GPU multiprocessors does not change the sample.
Each invocation needs a new directory.

```bash
python -m intentbench.studies.softmax_permissions --target triton --output row-triton
python -m intentbench.studies.softmax_permissions --target cutile --output row-cutile
```

The four runs of the generated program cross `fast_math` with an explicit
`denormal_fp_math` of `ieee` or `preserve-sign`. Fast math permits several
changes, including approximate elementary functions and reciprocal
transformations. Inspect the emitted sources to see which ones the
target used. The tutorial implementation is a separate fifth participant.

`comparison.json` contains the rounds, peak absolute errors against an
FP64 calculation, and counts of FP16 outputs that differ in storage from
the ordinary arm. A ratio above one means the policy is faster than the
named numerator. The measurements apply to finite inputs. They do not
establish equivalence on infinities, NaNs or inputs outside this sample.
Keep these results separate from the ordinary historical comparison.

## Comparing the same attention outputs

The three output choices add entropy, a second power sum, or entropy
together with second and third power sums to causal attention. The
generated implementations and the two handwritten controls return the
same requested outputs. The finite inputs use the authors' membership
definition of a valid segment.

```bash
intentbench run --suite revision --family generalization --device cuda:0 \
  --target triton --target cutile --tier matched-small --tier matched-medium \
  --tier matched-large --tier matched-tail --tier matched-few-heads \
  --tier matched-many-heads --jobs 1 --output statistics
```

The four main sizes have 1024, 2048, 4096 and 4093 positions. The last
size changes only the tail of the 4096 case. The two additional shapes
vary head count and length independently for the four-output program.
Keep these separate from the three equally weighted series.

The generated search has a total budget of twelve structure and launch
pairs. Both the handwritten single traversal and the statistics kernel
after Flash Attention have twelve candidate configurations. The split
arm times both calls and uses the FP32 log normalizer from the first call.
Five paired rounds compare the selected configurations. The four main
sizes also include two additional generated arms with the same 128 by 64
partition and launch. Only the joint moment pass changes between them.

In `matched_attention.csv`, select `population=main` for the twelve
comparisons per GPU and exit. Compute the geometric mean of `speedup`
separately for each contrast. `one_pass` compares the hand-written
traversal with the generated operator. `split` compares both reference
calls with that same operator. `joint_update` compares the two fixed
generated schedules, with separate accumulation as the numerator.
The paired interval resamples whole rounds. A cached selection reuses
its previous list of choices and incurs no new search during this trial.
The `head_count` and `interval` populations each answer a separate question.
Check `trials.csv` for missing or contended cases before summarizing.

### An observation on the same distribution

The fifth output is the probability of an input interval. Use the same
five-output task for the single-pass and split references. The following
examples select one GPU exit. Change the target and output directory for
the other exit.

```bash
intentbench run --suite revision --family generalization --device cuda:0 \
  --target triton --tier matched-4096-short --tier matched-4096-long \
  --tier matched-4093-short --tier matched-4093-long --jobs 1 --output ranges
python -m intentbench.studies.interval_observation --target triton --large --output increment
python -m intentbench.studies.interval_observation --target mojo --output boundaries
```

The independent increment run divides the five-output latency by the
four-output latency on identical inputs. A ratio of 1.10 means ten
percent additional time. The smaller boundary run checks six intervals
per shape, including empty, full, complementary and crossing intervals.
It accepts `--check-only` to omit the paired measurement. A separate
control gives one value channel the interval indicator. Its attention
output must agree with the selected probability, including when the
maximum moves outside the interval. The deliberately restricted
denominator fails this check on the uniform row.

The recorded IR tokens count static occurrences, including peeled
boundaries. Use the selected geometry and actual domain to calculate
dynamic work.

## Coupled state transfer

The [ordered-state study](synaptic-transfer.md) uses a delayed-reset
spiking neuron. It checks each intermediate event, both final states and
a split execution. It compares one author program across four targets
to fused controls. Keep the first unmodified run separate from any
subsequent compiler improvements.

## Isolating a local product

For an Intel host with AVX2, AVX-512BW and AVX-512 VNNI, run the three
Q4 projection sizes with the same serialized weights and activation inputs
as the product suite.

```bash
intentbench run --suite revision --family attribution --select q4_projection \
  --target mojo --device cpu --threads 8 --jobs 1 --seed 0 --plan
```

Replace `--plan` with `--output record-pairs` to measure. The outer axis
computes one or four weight columns per activation record. The local axis
uses byte dot products or adjacent byte pairs followed by a signed word
dot product. Both paths widen before the signed bias correction. Each
sample includes Q8 activation encoding and the complete projection.
Confirm that the two local variants use the same owner grain and column
group in the generated program. The separate product comparison retains
GGML as its reference.

The `checked-ranges` study fixes the grouped matrix program, reference,
eight worker warps, occupancy hint and load order. Its two factors are
the unmasked prefix split and moving the checked products outside the branch
with zero iterations on a failed predicate. The original `checked-products`
study explicitly retains the branch to isolate its own two factors.
The range transformation also changes which loads can use TMA. To isolate
that contribution, `checked-transfers` retains the zero-trip loops and
varies only the permission on their streamed panels at each prefix setting.
The initial query transfer, literal branch, CTA options and reference stay
fixed. Inspect the emitted instructions to establish actual TMA use.

For launches that report device resources, `artifact rebuild` also writes
`native_resources.csv`. Match rows by source, result index, program step and
launch row. A pre-stage runs separately from the selected main launch.
Requested launch options and observed counters occupy separate columns.
Blank entries denote missing observations. Triton's raw `n_spills` counter
can reflect local memory allocation and cannot by itself count executed
spill instructions. Resource records do not enter the speedup calculation.

For a separate cuTile resource diagnosis, put `cuobjdump` on `PATH` and
set `INTENT_BENCH_CUTILE_RESOURCES=1`. Bench inspects each prepared CUDA
binary after the first call, outside sample timing. If the system tool
cannot read the image, Bench can also use the inspection executable shipped
with an installed Triton package. The inspector column identifies the source.
The report distinguishes
static shared memory from any additional dynamic allocation. When the
tool or symbol is unavailable, the report records the reason and leaves
the counters blank. Leave the option off for cold-start measurements.

On Linux, `INTENT_BENCH_CPU_SMT=1` records load on other hardware threads
of the timed cores in `metadata.contention.occupancy.smt`. It uses the
existing two snapshots outside timing. A busy-core equivalent of 1 means
one logical sibling was busy throughout the window, or the same total work
was distributed over multiple siblings. Missing observations are null.
This observation does not change affinity or dispersion warnings. Check the field before
interpreting results on a shared host.

Set `INTENT_BENCH_CPU_USAGE=1` to diagnose page faults and scheduling
in paired CPU runs. Each `metadata.rounds[].cpu_usage` contains process
counters before and after the entire participant batch, including calibration
and warmup. Subtract the two snapshots to obtain minor and major page faults,
voluntary and involuntary context switches and CPU seconds in user and kernel
mode. CPU time sums over worker threads and can exceed wall time. Missing
snapshots are null. These readings sit outside the timed samples and do
not affect warnings, the allocator, or the measurement protocol.

For placement diagnostics on Linux, start the worker with an explicit CPU
mask and set `INTENT_BENCH_CPU_BIND_WORKERS=1`. Each paired comparison
binds its numbered Mojo and GNU OpenMP worker teams to that mask before
measurement, keeps the calling thread's full affinity for CPU discovery,
and restores worker affinity on exit. Missing or ambiguous teams and
conflicting masks fail the diagnostic. The default leaves affinity unchanged.
Check `metadata.cpu_worker_placement` for the actual worker counts.

Host entry measurements include allocation. When supplied at process
startup, numeric glibc heap controls for mmap, trimming, top padding and
arena count appear under `metadata.cpu_allocator_requests`. These are
requested settings. The harness does not change the host allocator.
Keep allocator and affinity diagnostics separate from stock runs and
use identical launch environments for all arms of a comparison.

For the historical GPU corpus, the default pair of rounds runs both
participant orders. Use `--paired-rounds 4` to repeat both orders in one
invocation. This keeps the per-round sample count, timer, cache policy
and search budget unchanged. Choose the count before running a cohort.
The FlashInfer comparisons and mechanism controls retain their own protocols.

Paired measurements retain the samples of every round. The IQR check
requires at least four round medians. A separate drift check applies when
two or more round medians are available. It warns when the largest and
smallest differ by at least 25% of the smaller median and at least 0.050 ms
per whole call. Both conditions must hold. Dispersion alone is advisory.
Keep all rounds and take the median of per-round medians for each arm.
Apply this rule to both sides before computing the speedup. Report the
paired interval alongside the point estimate. Device contention, failed
timing windows and unclassified warnings exclude a trial from performance
summaries. No sample is dropped based on its measured value.
Offline reconstruction repeats the drift check on the original samples,
including older runs. The participant table reports the absolute and
relative drift and marks affected rows with `round_drift_warn`.

The `column-dot` trial uses the historical BF16 activation and FP4 weight
projection. All arms use the same four-column register group and task
grain. The streaming schedule visits all rows for each group. The
resident schedule retains multiple groups and reuses the activation
rows across them. Both pack each weight column once. The local product uses widened
FP32 FMA or adjacent BF16 pairs with FP32 accumulation. Run on an AVX-512
BF16 host. Before interpreting the four paired rounds, check that both
pair arms emit `dpbf16ps` and the resident arms store more than one
column per private buffer. Keep the historical PyTorch comparison separate.

The `decoded-panel` trial uses the same author program and input on an AMX
BF16 host with oneDNN. It fixes the task grain and matrix dimensions across
four arms. The outer choice decodes a BF16 panel before each row tile or
once for all row tiles. The inner choice uses widened vector products or a
local oneDNN BF16 product with FP32 accumulation. Both include decoding,
packing and output rounding. Verify equal panel dimensions, the location of
the decoding loop and the presence of the local call only in the matrix arms.
Do not attribute a difference between this trial and `column-dot` to either
factor in isolation.

The `packed-product` trials use historical quantized GEMM, W4A8 and two
per-head projection inputs. For the quantized products the outer choice
decodes the right panel once for one or two row groups. For the projections
it moves the right-panel transpose outside the row-tile loop. The local
choice uses inline FP32 register products or a prepared oneDNN product.
The former workloads accumulate across depth tiles. The projections use
one complete reduction per call and overwrite the output panel.
The four arms within each workload use the same contraction
tile, input decoding, initial accumulator, and output conversion. The first
arm is the ratio denominator. The historical comparison with PyTorch runs
separately.

`projection_work.csv` covers these trials and the `indexed-chain` arms.
The host entry reports the executed binding after the call. The reader
checks the product sites and rejects a requested prepared product that
actually used the inline path. For the indexed chain, the input offsets
determine how many rows were live and how many were issued with padding.
The outer choice changes route grouping, state layout and operand shapes
together. Compare the local products at each fixed outer setting.
Packing bytes count FP32 panel writes. State-copy bytes count the two
explicit transfers per state slice in the row-major layout. These are
logical operations and do not estimate traffic at the DRAM interface.

```bash
intentbench run --suite revision --family attribution --tier packed-product \
  --target mojo --device cpu --threads 8 --jobs 1 --seed 0 --plan
```

For the measured run supply the eight-core environment with `--env` and
replace `--plan` with `--output projection-pairs`. Check the generated
program for one or two uses of each decoded panel, and for inline FMAs
or calls to `intent_brgemm_tile` as selected. Use all four matched rounds
to estimate the conditional gains and interaction.

For indexed reductions select `--suite revision --family attribution
--tier indexed-gather --select csr_spmv --target mojo` on an AVX-512 CPU.
All four arms use the same historical row offsets, values and table,
256-row task grain, and FP32 accumulator. The outer switch separates
complete packets from the scalar remainder. The local switch keeps the
signed 32-bit displacements for a native gather while preserving the
full base address and lane mask. Check the generated source and object
code for both changes. The fully masked arm with wide offsets is the
denominator. The separate historical run retains its library reference.

For sparse latent prefill, use `--suite revision --family attribution
--tier paired --select sparse_mla_prefill --target cutile`. One author
rounds the weights to BF16 once the peak over all selected keys is known.
The other rounds within each interval, then merges ordered partial moments.
Both keep every repeated occurrence and exclude holes. They share the same
external implementation, inputs, oracle, tolerance and clock. Their difference
includes a change in the location of rounding. The historical entry keeps
the whole-selection peak.

The latent decoder has an independent author comparison. Select
`--suite revision --family attribution --select absorbed_mla_decode --tier paired`
on a single exit. Both the complete-row and segmented formulations share
the historical inputs, tolerance, timer and external reference on that
exit. These are algorithm-level results. The historical task uses the
segmented formulation.

For CUDA split decoding, use
`--suite revision --family attribution --select splitk_mla_decode --tier paired`
on either Triton or cuTile. Both authors retain the same 512-token
partitions, FP16 partial vectors, FP32 log normalizers and final merge.
One computes a complete partition at once and the other folds consecutive
member tiles. This comparison inherits the submitted CUDA event protocol.
The unsplit decoder uses the submitted CUDA graph protocol.

Use `--suite revision --family attribution --select gemma_decode --tier paired`
to compare explicit logit masking with the bounded fold. Both stages use
the same window, soft cap and partition width. The bounded author intersects
each partition with the live key interval before computing score products.
The paired timings therefore include a change in the work expressed by the
author.

Use `--suite revision --family attribution --select sliding_window_attention --tier paired`
for the dense and online causal prefill authors. Both use the same exclusive
lower endpoint and inclusive upper endpoint. To isolate the compiler's
interval bound, keep the online author and toggle
`levels/execution/block::bound-segments`.

Use `--suite revision --family attribution --select attention_sink_prefill --tier paired`
to compare the dense logits author with the submitted online reduction.
Both include one per-head sink logit with zero value. The online version
merges it once after the causal fold. This pair measures author decomposition.

On CUDA, `--suite revision --family attribution --select gated_delta_application`
crosses two application precisions with two key multiplication orders.
All four choices form the Gram matrix from the original keys, invert the
unit lower triangular matrix in FP32 and accumulate both products in FP32.
The BF16 choices round the inverse and both complete right-hand sides
before multiplication. Compare precisions within either `(key * beta) * decay`
or `beta * (key * decay)`. Compare orders at fixed precision. The historical
binding keeps FP32 application with the latter order.
The offline report checks both author options on every arm. In
`effects.csv`, `beta_first_fp32` and `beta_first_bf16` compare orders at
fixed precision. `bf16_decay_first` and `bf16_beta_first` compare precisions
at fixed order. The interaction divides the second precision effect by
the first within each round. These effects describe author choices.

On SM120, `--suite revision --family attribution --select warp-panels --target triton`
crosses ordinary loads or host descriptors with issuing the full reduction
or two consecutive halves into one FP32 accumulator. It fixes 128 by 64
tiles, eight warps, three stages, and the original per-workload references.

On SM90, `--suite revision --family attribution --select prefix-issue --target triton`
uses the two Table 5 causal workloads and their FlashInfer reference.
The independent factors are ascending or descending CTA traversal and
native or paired warp-group issue. Every arm retains host descriptors,
one-step lookahead, 128 by 128 tiles, eight warps and two stages.
The paired implementation uses Triton's Gluon interface to issue two
independent local products and drain the outstanding accumulator on exit.

For paged GPU inputs, `--suite revision --family attribution --tier paired`
accepts `--select paged_gqa_decode` and `--select splitk_paged_attention`.
Both use FP16 queries and caches. The generated kernels use FP32 log masses.
The xFormers adapter retains its FP64 log workspace. The ordinary comparison
publishes FP32 split vectors and an FP16 result. The xFormers comparison
publishes BF16 vectors and a BF16 result, as in the submitted implementation.
The latter includes both dense and grouped authors in both precisions.
Compare the authors at fixed precision or the two precision contracts at
fixed decomposition. The independent FP64 reference is rounded to each
participant's output type. Table 5 keeps its own FP32 split vectors, FP16
result and FlashInfer protocol.

On Mojo, use the CPU host-call protocol with eight threads. Select
`splitk_mla_decode` for the same contiguous 512-token partitions,
`paged_mla_decode` for one interval per sequence, or
`paged_mla_decode_partials` for eight splits and a natural-log merge.
Keep the table, sequence lengths, split boundaries and
output allocation policy fixed. Compare compiler versions on the same
author program when reporting a compiler speedup.

For the Mojo `gemma_decode` case, the historical entry uses a clipped
member interval for each split. Select `--suite revision --family attribution
--target mojo --select gemma_decode --tier paired` to compare it with the
full-split masked program. Each uses the same preallocated BF16 partial
outputs, FP32 log masses, window, input fixture and PyTorch reference.
This comparison measures the choice of author decomposition.

`mla_prefill` has paired Mojo, Triton and cuTile entries. The online
author computes the two logits in separate contractions, adds them in FP32
and uses a shared positional key bank. Only the content key and value
banks follow the query head grouping. The historical entry keeps the
causal fold. The paired entry also runs the full score matrix author.

Use `--suite revision --family attribution --target bangc --select relu --tier pointwise`
to compare serial and overlapped transfers with scalar and vector local maps.
Each arm processes 65,536 half values per tile. The input, owner grid and
native operator clock stay fixed. CNNL participates in all four paired
rounds. The interaction uses only the four generated implementations.

The Xeon `grouped-panels` comparison runs one noncausal FP16 program
with two batches, 32 query heads, eight K/V heads, 16 queries and depth
128. Use eight physical cores and a warm native operator clock.

```bash
intentbench run --suite revision --family attribution --select grouped-panels \
    --target mojo --device cpu --threads 8 --seed 0 --output grouped
intentbench artifact rebuild grouped --inventory --output grouped-report
```

At K = 2,048, 4,096 and 8,192, the first axis packs a pair of panels
per query head or shares them across four heads. The second uses two
SIMD packets per register tile or three packets with a two-packet tail.
Both use the same 128-member segment. Each variant includes preparation
and both matrix products. The original K = 4,096 `input-reuse` pair
retains its allocating host clock and separate result.

`grouped_panel_work.csv` derives packing counts, input bytes and
register tile counts from the selected executable. Each product lists
the row, column and contraction extents, then register rows, packets
and lanes. Input bytes count repeated loads, and packed bytes count
FP32 panel writes. Physical DRAM traffic depends on caching. Vector FMA
counts cover the two matrix products before downstream instruction
selection. A changed denominator or a collapsed intervention invalidates
the comparison. Rows with device contention retain the work counts and
have no entries in `effects.csv`.

For the RVV `q4_k_decode-partials` and `q4_k_prefill-partials` trials,
`record_work.csv` reports the activation packing step and local product
counts. Grouped ownership issues four separate dot calls in this design.
The short partial tree loads a pair of four-bit values together and uses
both halves of the same packed byte. The payload columns count these
source reads excluding scale metadata, before native instruction selection
and hardware caching. The distinct quartet microkernel is outside this
factorial. Ragged tail trials check correctness only.

The GPU `causal-pipeline`, `causal-transfer`, `causal-columns`,
`causal-descriptors` and `causal-empty-prefix` trials use the same
128 by 128 partition. Run `intentbench artifact rebuild` on the
recorded trials to recover `segment_work.csv`. The loop histogram
comes from the emitted program evaluated over its actual grid.
The table counts QK and PV products including the peeled diagonal,
full-tile matrix FLOPs, visible score elements and operand bytes.
The two halves of a split PV product consume one loaded V tile.
Byte counts include rereads by different owners and exclude cache effects.

Triton stages and cuTile latency hints are different interventions.
A tile that permits TMA can still use ordinary loads. On SM90 the
`*_sites` columns count static instructions in the exact loaded symbol
using `cuobjdump` after preparation. Loop unrolling and predication
affect these counts. Blank fields indicate unavailable observations.
Keep the runtime's spill counter separate from local load/store sites.
Set `INTENT_BENCH_CUTILE_RESOURCES=1` to also inspect register and
static shared memory use for cuTile.

The MLU `matrix-issues` factorial crosses serial or overlapped input
supply with one full-height or two half-height matrix instructions.
Both implementations consume the same WRAM filter. Both retain the
FP32 partial accumulator and visit K in order. The K = 192 schedule
ends in a 64-element contraction. Rebuild `matrix_issue_work.csv`
to compare emitted barrier, filter and asynchronous transfer sites
with the dynamic panel and instruction counts. Each conditional
carry/no-carry instruction pair counts as one issue. Byte totals cover
activation reads and cluster-shared RHS loads under full tile ownership.
This comparison uses two implementations on the matrix unit. Report
the scalar implementation separately.

The `matrix-pipeline` comparison fixes the submitted FP16 output tile
at 256 by 256 per compute core. Four cores in a cluster share a right
operand slab. Both arms advance those slabs identically. Only transfers
into the compute core's local panel buffers change with prefetch. The
historical pair uses depth 192. The two revision pairs exercise depths
128 and 192. The default dense product may use a different placement.

The Mojo attention and statistics attribution trials compare three
organizations on the same input. Compare `projected` with `packets` for
column interleaving while segment products are disabled. Compare `packets`
with `panels` for the segment-product pass with interleaving enabled.
The latter may consume the column loop before interleaving runs. These
three measurements support two paired contrasts, without a factorial
interaction estimate. For these Mojo contrasts and the Mojo dual-projection
factorial, every arm uses four paired rounds with the native pilot, a
25 ms warmup budget and a 100 ms sampling budget. The pilot establishes
the counts before timing, with at least three samples per round. Keep
the recorded sample counts and the dispersion warnings. These settings
apply only to the revision comparisons, leaving submission clocks intact.

The Mojo `dual-projection` experiment fixes activation and weight packing,
owner assignment, depth slabs, and output precision. Compare `separate`
and `shared` for activation reuse. At either setting compare `inline`
with `brgemm` for the two local FP32 products. Both implementations carry
two independent sums until the last slab. Verify two register loops or
two additive BRGEMM calls in the emitted program. The tail case checks
numerical correctness only. Older `plain` and `prepared` host results
also changed the packing schedule and belong to a different comparison.

## Evidence stages

The CLI prints configurations in the registered order. This order defines
the four cells in a factorial comparison. The aggregate records
`command.check_only` and `command.check_reference` separately from each
registered trial. A verification run can check an otherwise timed program
without producing a latency. A timed run missing samples is incomplete.

Inspect both status and correctness before using a measurement. A missing SDK,
failed compilation, failed execution or failed reference remains visible. The
CUDA INT8 product tail uses the named `aten:padded_int_mm` adapter when a
reference check is requested. Every invocation pads the input matrices with
zeros, runs ATen integer GEMM, crops the result and adds the INT32 bias.
The timed sizes still use `torch` directly. All four use an independent
integer oracle.

The CUDA histogram reference compiles CUB's `DeviceHistogram::HistogramEven`
with a Thrust iterator for the floating-point to integer bin conversion.
The conversion runs inside the histogram call. Choose a matching CUDA compiler,
runtime headers, Thrust and CUB installation. Use the `nvcc` environment option
to select the compiler when multiple toolkits are installed. Inspect
`metadata.cub_version` on the reference row to identify the implementation.

The historical cuTile references for `dense_gemm`, `batched_gemm` and
`tilegym_dense_gemm` search the archived launch configurations in order.
H100 uses 36 candidates and a 60-second compiler timeout. RTX 5090D uses
40 candidates and a 120-second timeout. Both generated targets use the same
reference profile on a given GPU. The source tunes during validation and
reuses its choice during CUDA graph capture and paired timing. Inspect
`metadata.selection` on the reference row for the candidate list, launch
options and zero-based winning row. The cuTile dropout and split-K attention
reduction references retain their 30 and 48 candidates, respectively, with
the same per-device compilation budgets. Their reference rows record
`metadata.candidate_count` and `metadata.compiler_timeout_s`.

## Recompute saved evidence offline

Only IntentBench and its NumPy dependency are needed. Supply the artifact
directory, ordinary study directories or their aggregate `results.json` files.
Keep each version and repetition in its own export. A repeated coordinate
within the same device and study is rejected.

```bash
intentbench artifact rebuild verify-h100 --output report-h100
intentbench artifact rebuild verify-h100 --output report-h100 --verify
```

The first command writes a fresh directory. The second recomputes every
table and figure from the same inputs, in the same order. It fails on missing,
changed or stale files. This checks the derivation from saved measurements.
Run the installed profile separately to check the compiler and hardware.

Add `--inventory` to both commands to compare the inputs against the installed
study definitions. This writes `inventory.csv` with one row per registered
coordinate across all three suites, including unrun and held-out entries.
It only reads the plans and saved observations. The `positions` column counts
both historical source records when an intervention shares one paired trial.
If the same target is measured on several models, the sources, devices and
states are listed in input order. Rebuild successive runs on one model in
separate directories.

The inventory checks the saved plan, ordered configurations, declared input
overrides, measurement method, scope and cache policy where specified. It also
checks historical intervention keys and the author program for registered
submission operators. To inspect an older plan independently, omit
`--inventory`. Only supplied measurements contribute to the statistics.

Use `--inventory` to reconstruct `product_positions.csv` and
`product_families.csv`. Each timed position has a floor of 0.90×. The
geometric mean for each family must reach 1.00× across the full timed
population. The mean stays blank when a timing is missing, has contention
or has more than one device observation. Tail checks count toward
completeness and have no ratio. A family with a failed individual floor
or a pending tail cannot meet all targets.

When the original study tables are available, provide their root to
compare a single candidate with the submission.

```bash
intentbench artifact rebuild historical-h100 historical-x86 \
    --submission "$SUBMISSION" --output comparison
```

This command includes the inventory. It reads `data/gpu/results.csv`,
`data/cpu/{results,riscv}.csv`, `data/mlu/results.csv`,
`data/passes/results.csv`, `checks/table5.csv` and
`data/flashinfer/results.csv`. The last file supplies the underlying
Table 5 medians. The displayed ratios remain separate from ratios computed
from those medians. No installed compiler or device is needed.

To prepare a portable comparison directory from the original archive, run
`python tools/prepare_submission_tables.py --source "$SUBMISSION" --output comparison-input`
in the Bench checkout. Pass `--submission comparison-input` to the same
rebuild command on the reader's machine. The export retains the 24
FlashInfer attempts, including three errors, clock and shared-device
flags, and omits free-form notes and source locations. It checks the
reconstructed 590 positions before publishing the directory. Review the
remaining columns before distributing data from any other source.

`historical_positions.csv` retains every original position. Compare each
candidate latency with its own submitted latency, then check the reported
ratio and the current peer independently. Each intervention keeps both
latencies and counts its off/on ratio once on the enabled row. A single
measurement has no peer or speedup. `historical_groups.csv` uses the fixed
populations, with primary GPU tasks separate from supplementary tasks.
Incomplete groups retain counts and have no current geometric mean.
Worker placement and allocator diagnostics remain visible as
`cpu_diagnostic` and do not fill stock measurement positions.

| Output | Interpretation |
|---|---|
| `sources.csv` | Input order, planned coordinates, executed coordinates and remainder |
| `trials.csv`, `participants.csv` | Each trial and each arm, including status, stage and warning. `input1` denotes the first argument. `result_index` is zero-based in its aggregate and `record` is the relative case directory |
| `groups.csv`, `outcomes.svg` | Counts for verification, expected controls, measured comparisons and cases to review |
| `comparisons.csv` | Valid pairs with both medians, their reference / candidate ratio and round count. Two or more matched rounds also give a geometric mean of within-round ratios and a paired bootstrap 95% interval |
| `statistics.csv`, `speedups.svg` | Observed ratios grouped by device, target, arms and measurement protocol. Groups describe the supplied records and can be partial |
| `matched_attention.csv` | Direct single-pass, split and fixed-update contrasts with the search budget, cache status and paired intervals |
| `effects.csv` | Conditional effects and interactions from the four matched arms of an attribution study |
| `tuning.csv` | Search budget, choices, phase wall time and default / winner latency from the independent evaluation |

Files that require measurements are omitted when there are no corresponding
records. The calculation checks trial membership, seeds, round medians and
same-run comparisons. Failed, missing, contested and single-sided observations
stay visible outside the valid ratios. Historical GPU tasks with an incomplete
device and target grid are listed separately. The original historical CSV
files are evaluated by `python -m intentbench.studies.archive` and remain
separate from these new measurements.

## Provenance

Run metadata records the source workload, candidate root, compiler library,
device, input profile, baseline, timing scope, and command. Historical tables
remain under `results/` and new runs should use a separate output root. No hash
gate is part of the reader-facing interface.

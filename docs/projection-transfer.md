# Transfer across windows, products and ordered states

This study asks which decisions survive a change in the algorithm. It
uses two input sizes per program, including non-multiples of panel widths.
The author programs are in the compiler tree under `examples/linalg`.

| Program | Result and structural check |
| --- | --- |
| `filter_bank` | One-dimensional zero-padded cross-correlation with five taps |
| `image_features` | Two spatial axes, nine taps and an output-channel bias |
| `gram_residual` | Sum of absolute residuals of a self-product against an asymmetric matrix |
| `cross_residual` | Same output with independent feature tables of equal shape |
| `row_energy` | One sum of squared projected values per row |
| `lu_factor` | Elimination without pivoting on a strictly diagonally dominant matrix |
| `column_pivots` | First strict minimum in each column on and below its diagonal |

The two ordered programs check different obligations. In elimination the
compiler can pack the independent part of each row after the pivot scalar
has been published. The reference performs the updates in FP64. The column
selection exposes independent columns in the DSL and traverses each column
in increasing row order. Values, indices and the sign of zero must agree.
Neither program contributes a speedup against an external implementation.

## Run

Install IntentDSL and IntentBench, and include the compiler root in
`PYTHONPATH` to expose the example modules. Use a different, empty output
directory for each command. On a host with eight available CPU cores,
one possible placement is

```sh
export INTENT_CPU_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
taskset -c 0-7 python -m intentbench.studies.transfer --target mojo --output run-x86
python -m intentbench.studies.transfer_report run-x86 --output comparison.csv
```

On a single RISC-V core, set the thread counts to one and select
`--target rvv`. Use `triton`, `cutile` or `bangc` on the corresponding
accelerator host. The report command can take several run directories.
To check an individual example before timing it, add
`--check-only --program image_features --tier tail`. The default runs
all fourteen inputs on one target. Each run uses the model-selected
configuration, without candidate timing.

## Checks and comparisons

The inputs, seed and independent NumPy calculations are in
`src/intentbench/studies/transfer_inputs.py`. The floating-point references
accumulate in binary64 and round to the result type. The operands of the
matrix and window examples lie on a binary grid, so they are exactly
representable on reduced-mantissa matrix units. The elimination input
uses continuous random off-diagonal entries. Compare all fields with
relative tolerance 0.00002 and absolute tolerance 0.000002. Check pivot
indices and values exactly, including the sign of zero.

For the first five programs the external comparison uses PyTorch eager
operations with the same inputs, precision and complete output.
Convolutions use ATen. The matrix cases include both the matrix
multiplication and the output transformation and reduction. Output and
explicit intermediate tensors are allocated before timing. RVV has no
PyTorch comparison. The two ordered programs are numerical and
structural checks only.

The Gram comparison separately disables `reuse_symmetric_products` on
the same author program. The reduced result still consumes all entries
of the asymmetric target. A panel count measures product tiles, including
edges, rather than scalar instructions. On GPUs the producer grid gives
this count. Both settings must use the same local output tile and producer
launch parameters. A short, predicated pointer product can use a smaller
tile than an aligned one when the device would otherwise receive less
than a full wave of work. On CPU and MLU the count follows from the bound panel
dimensions and the active traversal in MLIR. Count the diagonal in full
and one copy of each paired rectangle. The report keeps this comparison
separate from the external one.

Each timed comparison uses six interleaved rounds. Host times cover a
prebound call on pinned cores, CUDA uses graph replay with cache flushing,
and MLU uses CNRT notifiers. Each round contains seven host or MLU samples
or fifty CUDA samples. The table shows the median of the round medians
in milliseconds and the median of the six paired reference/generated
ratios. These ratios need not equal the quotient of the two displayed
times. The full-grid control uses the same convention. Occupied windows
are excluded from ratios and remain visible in the records.

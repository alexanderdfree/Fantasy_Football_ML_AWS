### [FIXED] Experiment launch accepted incompatible grids and rejected two attention variants

**File(s)**  [Experiment worker](../../src/tuning/ab_batch.py),
[attention grid](../../src/tuning/ablate_attn_arch.py) and
[A/B dispatch](../../src/tuning/ab_harness.py) in `4c02cdf3`.
[Benchmark launch](../../src/batch/benchmark.py) in `38bf33b9`.

**What**  Checking names alone let a local two-grid batch-size sweep pass
the single-position Batch preflight. The eager entropy and self-attention
arms also sent experimental options through the production field list.
During consolidation, inspecting runner parameter counts misclassified K
and DST. A Batch benchmark could leave its caller in the launch directory.

**Fix**  Bind both required call signatures before submission. Pass the two
experimental settings through the recipe extension field. Use registered
frame support for dispatch and scope the working directory to submission.

**Lesson**  Exercise the resolved recipe and actual position adapters before
running a grid. Verify the caller's directory after both success and failure.
See the [checkpoint tests](../../tests/tuning/test_ab_batch.py),
[constructor tests](../../tests/tuning/test_ablate_attn_arch.py) and
[launch tests](../../tests/batch/test_batch_benchmark.py).

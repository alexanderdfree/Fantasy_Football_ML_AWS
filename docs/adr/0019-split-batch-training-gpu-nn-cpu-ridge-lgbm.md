# ADR-0019: Split Batch Training Into GPU NN And CPU Ridge/LightGBM Branches

**Status:** Accepted
**Date:** 2026-06-10
**Supersedes:** none
**Related:** ADR-0013, ADR-0017

## Context

In June 2026, profiling a monolithic `g6.xlarge` job showed that the base and
attention NN runs were launch-bound on the L4 and used little VRAM. Ridge and
LightGBM were CPU-bound and benefited from the existing `core_pool` leases.
At the time, Standard Spot quota allowed a CPU pool alongside the GPU pool.

In the WR probe on a 4-vCPU, 8-GiB c8a host, a single seed used about 1.4 GiB
RSS. Ten seeds run sequentially with dynamic core leases used about 1.7 GiB
and closed most of the performance gap to packing four workers, which used
5.5 GiB.

## Decision

The [Batch workflow](../../.github/workflows/train-batch.yml) passes
`--split` to [the launcher](../../src/batch/launch.py) when
`BATCH_SPLIT_ACTIVE=true`. Otherwise it submits one full job per selected
position. The changelog records when split mode was first enabled. Verify the
effective variable and run logs to identify the path used for a given run.

In split mode, each position has three jobs.

| Job | Queue | Responsibility |
|---|---|---|
| `nn` | GPU | Train the base and attention NNs |
| `cpu` | CPU | Train Ridge and LightGBM |
| `merge` | CPU | Wait for both branches, validate and combine their outputs, then run smoke checks and conditional publication |

The [merge implementation](../../src/batch/train.py) checks the staged
manifests and metrics against the [build plan](../training-build-plans.md)
and pinned data release. Each CI attempt uses a distinct split run ID.
The default staging paths are

```text
s3://${S3_BUCKET}/split-runs/{run_id}/{POS}/nn/
s3://${S3_BUCKET}/split-runs/{run_id}/{POS}/cpu/
```

The launcher requires `FF_JOB_DEFINITION_CPU` and `FF_JOB_QUEUE_CPU` for
split jobs. The workflow supplies these and pins separate CPU and GPU
job-definition revisions.

For automatic runs an already published descendant may cover the requested
positions. The [submission guard](../../src/orchestration/coalesce_batch.py)
checks ancestry, data, execution settings, publication evidence and the
approved snapshot before skipping any compute. Manual runs remain independent.

Workers avoid disposable local cache writes. With optional prepared-frame
sharing, the CPU branch can publish the three prepared frames before fitting.
NN makes one lookup and validates the immutable plan, data, recipe, payload
and local inputs. Any miss or rejected handoff retains local preparation.
The merge dependency and publication checks are unchanged. See the
[resource controls](../../infra/batch/RESOURCES.md) for rollout and rollback.

## Consequences

- GPU jobs spend their time on NN work. The [CPU pool](../../infra/batch/setup.sh)
  combines `c8a.xlarge` and `m8a.xlarge` in one compute environment with a
  configured limit of 64 vCPUs. Actual concurrency depends on quota and capacity.
- CPU branches start `src.shared.core_pool` with one active worker, cap BLAS
  and OpenMP threads at one, and lease the allocated cores dynamically for
  Ridge CV and LightGBM.
- Only the merge job can [publish a complete model](0011-smoke-test-gate-always-stable-artifact.md).
  Serving follows the separately built [prediction snapshot](0027-versioned-prediction-and-execution-contracts.md).

## Rejected Alternatives

- **Keep monolithic GPU jobs and only raise GPU quota.** This spends scarce G/VT
  Spot quota on CPU-bound Ridge/LightGBM stages and does not improve NN
  launch-bound throughput.
- **Pack many CPU seeds as fixed worker processes.** It is fast, but duplicates
  data prep and raises memory pressure. Dynamic-core sequential nearly matches
  the timing for the measured workload with much lower RSS.
- **Publish partial branch artifacts directly.** Rejected because serving and
  smoke-test contracts expect a complete per-position artifact directory.

## Changelog

- 2026-12-26 · Add verified supersession checks, per-attempt resource
  measurements and single-use cache defaults. Make prepared-frame reuse
  and the smaller merge request independent opt-ins. Keep multi-position
  GPU packing isolated to the benchmark until the native gates pass.

- 2026-07-13 · **Split branches now report `*_ranking`** (top-12 hit rate /
  Spearman): the branch short-circuit in `src/shared/pipeline.py` skipped
  `compute_ranking_metrics` entirely, so every split-mode history row since the
  2026-06-11 default flip recorded `{model}_top12 = 0` (the summary's silent
  0-default; MAE/R² were unaffected). Rankings are now computed per trained
  family in the branch jobs and forwarded by the merge (whose metrics assembly
  moved to the pure, unit-tested `_merged_split_metrics`); a missing ranking
  surfaces as `null`, never 0. The 06-11 "byte-identical" validation below
  compared per-model MAE/R², not the full summary row — which is how this
  slipped through.
- 2026-06-11 · **Split mode enabled as the production default**
  (`BATCH_SPLIT_ACTIVE=true`) after the first full 6-position split run
  (workflow 27324790653, image `ed14915b`, seed 42): 18 jobs (6 nn → GPU queue
  rev 270, 6 cpu + 6 merge → CPU queue rev 19), all SUCCEEDED; merge
  dependencies honored; freshness gate + benchmark append green; **metrics
  byte-identical to the same-image monolithic baseline for every model × every
  position (Δ=0.0000 incl. Ridge data-identity)**; per-position branch elapsed
  nn 20–56 s / cpu 4–19 s / merge <1 s, end-to-end ~8 min. Rollback: unset the
  repo variable.
- 2026-06-10 · Initial decision: opt-in split Batch mode with GPU NN branch,
  c8a CPU Ridge/LightGBM branch, staged S3 artifacts, and merge-only manifest
  promotion.

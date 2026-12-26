# AWS resource validation for PR #1680

**Decision** — Keep the stock GPU AMI and independent Batch jobs. Leave the
CPU image, shared prepared frames, smaller merges and serving size behind
their individual switches. The CPU image and compact merge passed functional
checks. A 1 vCPU / 2 GiB serving task is the strongest smaller candidate for
a service canary. No production cutover was part of this test.

[Machine-readable measurements](../../benchmark_history/audits/2026-12-26-aws-validation.json)
include input and image identities, stage timings, CPU, memory and disk
counters, and per-zone latency. [Six-position local CPU run](../../benchmark_history/2026-12-26T06-01-50_278bd6eb.json)
records the integrated training source fingerprints. The experiments used
us-east-1. Training, packing, canaries and application tasks used Spot.
Image builds and helper tasks are separate from training timings.

## Revisions and inputs

The first comparisons used production revision `649ae2f5` and images built
from `a353ab8f` and `c3baec3d`. These are the source stamps inside the
measured images, even where branch history changed. The later tests include
the shared training, deployment and snapshot changes in #1682 (`ec139c39`).
The integrated CPU and CUDA images were built from `278bd6eb` in Actions
run `51906273135`. The source-specific dispatch did not register production
jobs or move image aliases.

The producer replay verified and reused the 153-file release `6d0f7493…`.
It rebuilt derived data from captured sources on 4 vCPU / 16 GiB Fargate
Spot tasks. Times exclude the container pull and input hydration.

| Code | Split construction (s) | Producer (s) | Result |
|---|---:|---:|---|
| Initial PR, two runs | 879.7 / 1,175.4 | 906.7 / 1,215.9 | First exact comparison detected order-dependent sums |
| Grouped windows and deterministic sums, two runs | 39.4 / 38.5 | 78.2 / 77.2 | Both split sets byte-identical across hash seeds 0 and 6 |
| Integrated producer `8627a35c` | 28.0 | 53.2 | Release `51dff820…`, same producer fingerprint as `278bd6eb` |

The initial timings are controls from this PR before the window rewrite.
Host placement varied. The final build peaked at 3.24 GiB in the measured
cgroup interval. Its train and validation splits differed from the original
release in eight and one `inherited_opportunity` values respectively, each
by one float64 ULP, at most 3.56 × 10⁻¹⁵. Sorting player IDs made summation
deterministic. All values matched at float32 precision. The test split was
byte-identical. The only other file change was the weekly reference creation
time. Between the fixed and integrated producer outputs, 152 of 153 files
matched byte for byte and only that time differed.

A separate live play-by-play check made 14 provider calls for 39 projections
across 14 seasons. Every projection matched the captured reference. The
temporary cache occupied 9,843,758 bytes. The six-position S3 publication
fixture also ran on the integrated code. A verified covering successor
allowed a skip. Corrupting its snapshot restored the normal submit decision.

## Model comparisons

Fresh L4 fits use seeds 42, 43 and 44 and all six positions. The checks cover
the production feature matrices and targets, raw stat predictions, fantasy
scoring, selected checkpoints, ranking and subgroup results. Compare
`weekly_depth_starters` and `elite_top24` as headline cohorts. The comparison
makes no accuracy winner claim. Summed times across parallel workers are
work measurements, not elapsed fleet time.

On the original release comparison (`649ae2f5` vs `c3baec3d`), the nine
RB/WR/TE prepared frames with float64 differences matched after conversion
to model inputs. A second fresh baseline used the candidate data explicitly
in a nonpublishing control. All 18 pairs then matched at full frame precision.
Both comparisons matched all 480,000 raw predictions, 95,532 fantasy totals,
cohort results, errors and selections per arm over 7,961 test rows per seed.
Both arms recorded 142,910 CUDA graph replays. On matched data, summed
preparation fell from 245.7 to 22.5 seconds and summed cell time from
726.0 to 481.5 seconds. These runs share the candidate arm.

## Split training

On `c3baec3d` at seed 42 all 90 Batch jobs succeeded on their first attempt.
ECS digests matched for every task. All 38 merges passed model loading and
prediction smoke checks. All 44 within-position comparisons matched training
and evaluation identities, cohorts and CPU output. The 32 comparisons on
the same GPU family matched all persisted metrics, rankings and selections.
Cross-family neural results differed in the other 12 comparisons.

| Change | Observed result | Limit |
|---|---|---|
| CPU-only PyTorch | Compressed image 3,570 → 527 MB. Median pull 76.49 → 11.15 s | Same six CPU hosts, CUDA image first. Host provisioning was already warm on the second run |
| Bypass one-use caches | Trainer writes 2.90 → 1.89 GB (−34.8%). Summed preparation 16.2 → 13.0 s | Process I/O counters exclude other processes and image pulls |
| Prepared handoff | Three hits, WR miss and successful fallback. CPU-first WR replay hit. GPU preparation 8.2 → 5.3 s | Fan-out increased from 39.223 to 49.473 s. Leave opt-in |
| Compact merge | 4 vCPU / 7,500 MiB → 2 vCPU / 3,584 MiB. Six hosts → four. Peak 0.313 GiB | Identical staged inputs, merge-only spans 13.174 vs 13.176 s |

On the integrated CPU image a separate negative control deliberately supplied
the wrong source SHA and no task role. Preflight rejected both attempts before
training. The early observer timeout retained the last observed status. Both
attempts recorded start and failure events, exit code 2 and the matching
attempt number. A real Spot reclamation could suppress the last sample.

## GPU packing

The first run found a cache identity that changed between source imports and
bytecode reloads. After switching to semantic code identities, the original
`c3baec3d` CUDA environment ran a new full grid with the corrected feature
cache module. Each GPU completed 72 fresh cells across three seeds and four
widths on a dedicated 16-vCPU Spot host. Each width matched its own family's
width-one inputs, cohort results and all 480 MAE/RMSE comparisons.

| Width | L4 GPU-s / slowest pack s / peak MiB | A10G GPU-s / slowest pack s / peak MiB |
|---:|---:|---:|
| 1 | 89.89 / 20.26 / 643 | 105.96 / 22.59 / 719 |
| 2 | 50.98 / 20.58 / 1,189 | 58.04 / 22.95 / 1,341 |
| 3 | 37.86 / 20.53 / 1,616 | 42.82 / 24.29 / 1,866 |
| 6 | 21.47 / 21.47 / 3,054 | 26.11 / 26.11 / 3,530 |

Times are medians over seeds, measured by running packs sequentially on one
host. VRAM peaks are sampled device-wide. L4 passed the capture comparison.
On A10G the RB attention optimizer fell back to eager execution at width
three, seed 44, after CUDA invalidated a stream capture. The strict check
rejected that sweep. Lower summed GPU time cannot establish faster Batch
turnaround. Provisioning, hydration, retries, merge and publication are outside
this measurement. The production scheduler is unchanged.

## Warm image

All 32 jobs succeeded on 12 distinct Spot hosts. Three fresh pairs per family
ran RB first, with further jobs covering all six positions. All 16 paired
model and cohort comparisons matched. The baked source was `a353ab8f`.
Execution used `c3baec3d` with matching GPU dependency layers.

| Median paired saving, stock minus warm (s) | Pull | Execution | Pipeline | Total |
|---|---:|---:|---:|---:|
| L4 | 68.981 | −108.000 | −26.3 | −37.616 |
| A10G | 69.200 | −71.782 | −17.5 | −27.968 |

The pipeline is part of execution. Do not add columns. Both families failed
all three non-regression checks. Median initialization on L4 rose from 1.8 to
61.8 s and on A10G from 2.0 to 39.4 s. Process reads rose from about 0.01 to
0.35 GiB. Root-volume read latency increased while CPU seconds stayed similar.
These observations are consistent with first access to snapshot blocks adding
latency. A separate two-host L4 pilot requested 300 MiB/s initialization on
the warm root. The Batch-generated template omitted the rate and the attached
volume reported default initialization. That pilot provides no evidence of
accelerated initialization and is excluded from the gate. The unsupported
control was removed. The [controller](../../infra/batch/WARM_AMI.md) must
reject these results for activation.

## Serving

The first ARM64 Fargate Spot sweep exercised all four task sizes. Follow-up
runs used two zones, two Gunicorn workers per task and independent S3 copies
of two verified generations. The traffic driver offered 12 requests/s per
task and a 24 requests/s burst over private addresses without an ALB.

An intermediate cached build omitted eight generation headers during worker
reload. A request that arrived before hydration now pins the generation that
became available under the cache lock. The final run (`4c253aee`) passed
15,480 timed requests and 144 additional probes. All 1,434 player lists
matched the uncached bytes, all 1,290 snapshot responses passed integrity
checks, and all API generation headers matched. Each of the 24 original
and replacement workers served a verified generation.

| Task size | Warm full-list p95 after reload, ms (1a / 1b) | During reload, ms (1a / 1b) | Peak RAM, MiB (1a / 1b) |
|---|---:|---:|---:|
| 2 vCPU / 8 GiB | 34.2 / 36.2 | 519 / 742 | 1,056 / 1,065 |
| 1 vCPU / 2 GiB | 34.1 / 34.4 | 414 / 422 | 890 / 949 |
| 0.5 vCPU / 2 GiB | 33.9 / 35.4 | 2,627 / 2,289 | 921 / 936 |

For 1 vCPU / 2 GiB the uncached post-reload p95 was 447 / 929 ms. New
workers still pay the first serialization per generation. Placements varied
and the cached round added two tasks to the driver. Keep production capacity
unchanged until service-level latency and deployment headroom are checked.

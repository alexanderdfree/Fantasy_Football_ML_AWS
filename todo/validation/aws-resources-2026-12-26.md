# AWS resource validation for PR #1680

**Decision** — Keep the stock GPU AMI and independent Batch jobs. Leave the
CPU image, shared prepared frames, smaller merges and serving size behind
their individual switches. The CPU image and compact merge passed functional
checks. A 1 vCPU / 2 GiB serving task is the strongest smaller candidate for
a service canary. No production cutover was part of this test.

[Machine-readable measurements](../../benchmark_history/audits/2026-12-26-aws-validation.json)
include input and image identities, stage timings, CPU, memory and disk
counters, per-zone latency, and the fingerprints and metrics of intermediate
CPU runs. Only the original baseline and latest six-position run from these
experiments appear as separate entries in benchmark history. The experiments used
us-east-1. Training, packing, canaries and application tasks used Spot.
Image builds and helper tasks are separate from training timings.

## Current integration

The [six-position CPU run](../../benchmark_history/2026-12-26T06-57-07_903e9a1e.json)
on `903e9a1e` includes the chronological fitting rules from #1683.
A fresh Fargate Spot run used its verified producer archive with the
`6e79abf2` CPU runtime, yielding release `d1f700fb…`. The 155 files
matched their hashes. Its 56 producer inputs and six training fingerprints
match the source in `c6f0885b`. The benchmark reports all 17 cohort records
for each position on the retrospective 2025 split. It does not grade a
prospective forecast. See #1680 for the final paired CUDA comparison
against `2788a3d1` on these same inputs.

The updated packing and AMI validators check partial and empty populations,
coverage, rankings and per-model counts. The earlier AMI measurements below
remain ineligible under both their original performance gate and the expanded
cohort contract. The controller also checks the effective worker settings,
producer, registry, idle fleet and nonterminating update policy.

## Python 3.15 and the shared refresh implementation

The image pair in Actions run `51910758927` uses `6e79abf2` with Python
3.15, Torch 2.16 and CUDA 13.2. It incorporates #1687's grouped histories,
parallel loaders and early release of intermediate frames. Each historical
season has one lock and one temporary Parquet file with only the columns
needed by the three play-by-play consumers. The PR also retains deterministic
role summation, batched team concentration calculations and verified atomic
file installation.

The six-position CPU benchmark on `6e79abf2` used release `46c6a2b1…`. The CPU image built it from a fresh provider
capture on 4 vCPU / 16 GiB Fargate Spot. It verified all 155 files and all
56 producer hashes, including the workflow file. Split construction took
3.4 seconds, and the producer took 26.2 seconds. The preceding Python 3.15
capture before #1687 took 34.7 and 89.6 seconds respectively. These timings
include changes from both PRs, independent provider requests and different
placements. They cannot isolate the effect of #1680 on the new base.

All three Parquet splits matched byte for byte across the two captures immediately before and after #1687. The 68 other byte differences were 66 provider retrieval times,
the weekly reference creation time, and the ordering of the 66,453 contract
rows. Each contract key was unique. All columns matched after sorting by
player and season.

## Revisions and inputs

The first comparisons used production revision `649ae2f5` and images built
from `a353ab8f` and `c3baec3d`. These are the source stamps inside the
measured images, even where branch history changed. The later tests include
the shared training, deployment and snapshot changes in #1682 (`ec139c39`).
The integrated CPU and CUDA images were built from `278bd6eb` in Actions
run `51906273135`. The source-specific dispatch did not register production
jobs or move image aliases.

**After #1681** — The next integration incorporated the season tracker in
#1684 and the snap-history, cache and serving fixes in #1681. Run
`51908491903` built both training images for `8e333f04`, including the
requirements and workflow files needed for the packing preflight. A new
Fargate Spot capture produced release `96a8ac15…`. All 155 files and 55
producer hashes verified. The original snap feed now includes 23,832
supplemental 2012 records. Split sizes were 75,548 train, 7,385 validation
and 7,417 test rows before position-specific loaders. Of 6,365 matched
2013 player-position-weeks, 5,056 now include prior-season mean snap
percentage, up from zero on the older capture. The `8e333f04` CPU run used the updated release. Capture and construction
took 99.8 seconds, including 41.4 seconds to build splits. Earlier timings and
counts below pertain to their original input cohorts.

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
allowed a skip. A further test resolved two pairs of real, pinned Batch
definitions. Changing the inherited AMP dtype on a local copy of the newer
definition or corrupting the test snapshot restored the normal submit decision.

## Model comparisons

Fresh L4 fits use seeds 42, 43 and 44 and all six positions. The checks cover
the production feature matrices and targets, raw stat predictions, fantasy
scoring, selected checkpoints, ranking and subgroup results. Compare
`weekly_depth_starters` and `elite_top24` as headline cohorts. The comparison
makes no accuracy winner claim. Summed times across parallel workers are
work measurements, not elapsed fleet time.

**After #1681, before the runtime upgrade** — All 18 pairs on `96a8ac15…`
(`0d3f8688` vs `8e333f04`) matched on the complete 480,000 raw predictions
and 95,532 totals per arm, inputs, metrics, cohorts and selections. Each arm
recorded 139,348 graph replays. Summed training-cell time fell from 717.29
to 474.66 seconds and preparation fell from 244.0 to 22.5 seconds. #1687
subsequently incorporated much of the optimization into the baseline.

**After #1682** — On release `51dff820…`, all 18 same-host
L4 pairs (`ec139c39` vs `278bd6eb`) used independent eager fits with
FP32/TF32 and no result reuse. The baseline was a nonpublishing control
on the same input bytes. All prepared frames, 480,000 raw predictions and
95,532 fantasy totals per arm matched exactly, as did selection records,
error metrics, rankings and cohort results. Each arm recorded 142,910
CUDA graph replays. This measures equivalence on the 2025 development
season, with 7,961 test rows per seed. It provides no prospective verdict.

| Summed seconds per seed, mean ± sample SD | Main | PR | Reduction |
|---|---:|---:|---:|
| Input preparation | 80.900 ± 0.265 | 7.433 ± 0.058 | 90.8% |
| Full training cells | 239.219 ± 0.983 | 159.289 ± 0.477 | 33.4% |

The cell timer includes reports and model archiving. It excludes fleet
startup, image pulls and uploads. Median preparation fell from 28.5 to
2.1 seconds for RB and from 27.4 to 1.9 for WR. K and DST remained at
0.3 seconds. The raw record includes paired counts and per-seed times.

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

On `278bd6eb` all 18 additional Spot jobs succeeded on the first attempt.
The four eligible NN branches reused prepared frames. All six compact merges
passed model loading and prediction checks. All 18 comparisons against prior
results on the same GPU family matched. TE had no earlier A10G control.
The RB smoke took 213 seconds. The other five positions took 455 seconds
after the CPU fleet scaled down during GPU startup. Their merges waited
139–184 seconds after the parents finished and ran for only 3.8–4.3 seconds.
Smaller tasks do not remove that provisioning delay.

On the integrated CPU image a separate negative control deliberately supplied
the wrong source SHA and no task role. Preflight rejected both attempts before
training. The early observer timeout retained the last observed status. Both
attempts recorded start and failure events, exit code 2 and the matching
attempt number. A real Spot reclamation could suppress the last sample.

A Python 3.15 RB smoke on `6e79abf2` verified all three ECS digests.
The CPU image was 681 MB compressed versus 3,751 MB for the CUDA image
(81.9% smaller). The L4 worker reused the CPU worker's prepared frame.
The 2 vCPU / 3,584 MiB CPU merge loaded the GPU-trained models, passed
the prediction smoke check and used 0.347 GiB peak cgroup memory. It ran
for 3.7 seconds. End-to-end time was 275 seconds including GPU startup.
A separate single-seed QB smoke on L4 matched all model results against
`c1612f4e`. Preparation was 1.0 second in both arms.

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
rejected that sweep. A separate same-host repeat of RB, QB and K with seed
44 captured successfully. It reproduced the scores and did not establish
the cause of the intermittent fallback. The original failure stands.
Lower summed GPU time cannot establish faster Batch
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

## Maintenance

The ARM64 maintenance image from `278bd6eb` staged a historical snapshot
on a 4 vCPU / 16 GiB Fargate Spot task. It fetched each of the six approved
model bundles once, verified 153 input files and produced one four-file
generation with 7,961 rows and 23,742,815 bytes. Staging took 21.6 s and
23.33 CPU-s. Peak cgroup memory was 2.119 GiB. The builder fetched auxiliary
expert data. Subsequent offline hydration made zero network attempts and
verified the snapshot, its ETag and all 84 model, scoring and position
combinations. The approval records and serving pointer were unchanged.

The same checks ran again after the dependency upgrade on `6740a493` with
release `5557f1dd…`. The ARM64 image used Torch 2.16.0+cpu. Its 155 files
and six single-download model pins were intact. The builder produced one
23,743,499-byte generation in 19.4 seconds using 21.09 CPU-seconds and a
2.168 GiB cgroup lifetime peak. All 84 slices passed. This check preceded
the #1687 changes to data loading.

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

After integrating #1684, the offline Docker diagnostic exercised all four
sizes against the same two generations. A further threaded regression
reproduced a readiness response with different body and header generations.
On `3d079c84`, a targeted two-zone Spot run verified 660 responses each
from `/ready` and `/health?readiness=1`. All 1,320 headers matched their
bodies, including 520 during refresh and 240 during worker replacement.
The subsequent integration keeps #1681's shared request-capture helper.
Its `8e333f04` rerun also passed all 1,320 readiness checks, with 3,960
timed requests and 48 extra probes across the two zones. Local regression
tests check cold and warm publication races on that code.

On the upgraded Python 3.15 ARM64 image (`6e79abf2`), all 3,960 timed
requests and 48 additional probes passed. In particular, 1,320 readiness
responses matched their generation headers, 378 player-list responses and
330 snapshots matched their expected bytes. At 1 vCPU / 2 GiB, warm
post-reload full-list p95 was 12.4 and 14.4 ms. The shorter readiness test
used a different request mix from the earlier six-task performance comparison.

## Resource lifecycle

The trials used isolated, versioned experiment objects and temporary task
and job definitions. Keep immutable release manifests, plan-owned receipts,
models and image digests for provenance. The warm candidate and backing
snapshot were removed after the failed gate. No production service update,
promotion, scheduler change or repository-variable change was requested.

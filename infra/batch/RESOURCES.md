# Batch resource controls

Compare runs at the same data release, code, seed, positions, precision and
graph settings. Check effective job overrides and image references as well as
repository variables. Training and canary submissions incur AWS charges.

## Default behavior

The automatic push workflow registers a plan **after** selecting compatible
immutable data. An older commit can wake up after a descendant has already
submitted all its work. The older run checks for previously advertised plans
under `train-candidates/v1/` for the same dataset and execution settings.
Hints expire from consideration after 30 minutes. They grant no publication
rights. Each candidate must cover all requested positions, share the seed,
split mode and rollback epochs, and descend from the exact first-parent history.
The guard reads both plans' pinned job definitions. It compares inherited
settings such as AMP and optimizer graphs after applying launcher overrides.
Different resources, secret references, a missing revision or an unreadable
definition leave the original submission path in place.

The older workflow waits up to ten minutes for the newer plan's own success
marker, model receipts, stable automatic promotions and verified serving
generation. It skips only when these match. A skip writes no success marker,
history or rollout. Missing evidence, an inaccessible index or a timed-out
candidate leaves the original submission path in place. Neither running jobs
nor manual dispatches are canceled. A later announcement can still race the
check. Set `FF_BATCH_COALESCE=false` in GitHub to disable this optimization.

Isolated Batch training workers skip local prepared-feature pickles and
Feather split caches. Memoized experiments and persistent EC2 workers retain
their own cache policy. The original data stability checks remain in force.
For a controlled baseline, set the repository variables
`FF_BATCH_FEATURE_CACHE_DISABLE=0` and `FF_BATCH_FEATHER_CACHE_DISABLE=0`.
The equivalent launcher environment names omit `BATCH_`.

## Opt-in comparisons

Change one setting at a time. Leave these variables unset until evaluating
the corresponding change. Verify both the baseline and candidate served
artifacts, per-model results and paired cohorts before rollout.

| GitHub variable | Candidate | Rollback |
|---|---|---|
| `BATCH_CPU_IMAGE_ACTIVE=true` | Build the CPU wheel variant for CPU and merge, retaining the full Git SHA across both images | Unset and rebuild both job definitions |
| `FF_BATCH_COMPACT_MERGE=1` | Request 2 vCPU and 3,584 MiB for merge only, preserving model loading and prediction smoke checks | Unset before the next submission |
| `FF_BATCH_SHARED_PREPARED=1` | Offer QB/RB/WR/TE prepared frames from CPU to NN in the same verified split run | Unset before the next submission |

**CPU image.** On a new installation, run setup with `BATCH_CPU_IMAGE_ACTIVE=true`
in its shell to provision `ff-training-cpu` in the training region. Setup
and publishing verify [ECR tag immutability](https://docs.aws.amazon.com/AmazonECR/latest/userguide/image-tag-mutability.html)
with the sole exclusion `latest`. If an existing repository fails that check,
review its consumers before changing its policy. With owner approval use
`aws ecr put-image-tag-mutability --repository-name ff-training-cpu --region "$AWS_REGION" --image-tag-mutability IMMUTABLE_WITH_EXCLUSION --image-tag-mutability-exclusion-filters filterType=WILDCARD,filter=latest`.
Verify CI can describe repositories and images, read manifests and push
images, and that ECS can pull both repositories. Use the manual
`build_cpu_image=true` input on a non-main ref to create a candidate by SHA.
That dispatch does not advance production job definitions. Test a CPU fit
and merge with the exact CPU image, including the smoke load of GPU-trained
artifacts. After validation, the GitHub variable enables the new variant on
the next main build. Retries check imports, device and baked source against
the existing digest and reuse it. Only a successful main build of every
selected image can advance `latest`, after any required Batch registrations.
The GPU tag still advances in EC2 mode. Only the CPU rollout switch enables
promotion of the CPU tag. Already pinned plans keep their original revisions.
Both variants install the generated PyTorch requirements in a separate
layer ahead of common dependencies. Check the [warm AMI recipe](WARM_AMI.md)
again after a dependency or base layer change.

**Prepared frames.** The CPU trainer writes a disposable, checksummed
Parquet entry through the experiment result store. The run key covers both
images via the plan, the split run, position, input and recipe identity and
PyArrow version. NN tries once. A miss, invalid payload, schema drift or
changed inputs leads to local preparation. No dependency is added between
the trainers. Compare `prepared_handoff` results and transfer seconds with
the cost of repeated preparation, including CPU serialization on misses.
K and DST retain their native input path.

**GPU packing.** This is an isolated benchmark. Use one dedicated native
Linux L4 or A10G host with NVIDIA MPS and a materialized release. Preflight
checks the device name, raw release marker, split seal and each input's size
and checksum. Inspect the plan before running the smoke or full grid. Use
fresh output directories.

```sh
python -m src.analysis.benchmark_gpu_packing --dry-run
python -m src.analysis.benchmark_gpu_packing --positions RB --seeds 42 --widths 1 --data-root data --output /tmp/ff-single
python -m src.analysis.benchmark_gpu_packing --data-root data --output /tmp/ff-packed
```

The grid compares 1, 2, 3 and 6 simultaneous processes over three seeds.
Inspect MPS membership, actual capture, per-head differences, memory,
GPU-seconds and the slowest pack. A single host simulates parallel hosts
by running groups in succession. The [production scheduling gate](../../todo/proposed-adr-warm-mps-packed-training.md)
still requires a real turnaround comparison. The December A10G trial had
one graph fallback despite matching predictions. Production
uses the existing independent jobs. Keep eager training, precision and seed
selection unchanged during comparisons.

## Evidence to collect

See the [December Spot validation](../../todo/validation/aws-resources-2026-12-26.md)
for measured resource use, failed controls and the scope of each comparison.

- Join the `batch_resources_start` and `batch_resources` JSON records in
  `/aws/batch/job` by job ID and attempt. Account for each reclaim and OOM.
  An absent end record leaves peaks unknown. CPU-seconds include waited-for
  children. Sampled filesystem and cgroup measurements may include other
  processes. Disk counters measure charged storage I/O. The NVIDIA sidecar
  covers pipeline work at 500 ms resolution, while allocator peaks can
  reset at epoch boundaries. Short peaks can escape a sampler.
- Compare the persisted `batch_lifecycle/` records. Measure the span from
  first submission to final stop. Merge queue time includes dependency
  waits. `ready_to_start_s` removes that wait. `image_pull_s` is the
  final ECS attempt's pull when the task is retained and the workflow
  can call `ecs:DescribeTasks`. Missing measurements are unavailable.
- Profile local feature preparation on fixed inputs with
  `python -m src.analysis.profile_feature_build RB WR TE -j 3 --output-dir /tmp/ff-profile`.
  Compare complete training runs separately because profiling adds overhead.
- Compare [serving task sizes](../aws/README.md) and [warm GPU starts](WARM_AMI.md)
  independently. A fast image pull alone cannot justify an AMI promotion.

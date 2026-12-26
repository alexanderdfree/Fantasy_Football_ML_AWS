# Training dataset and publication identities

Training selects [ADR-0026's immutable data release](adr/0026-coherent-training-data-releases.md)
before submitting jobs. Its SHA-256-addressed manifest covers raw inputs, train/validation/test
splits, and any captured provider responses. Each file has a digest and size.
The producer fingerprint comes from the selected image commit's data-building
sources, even if the workflow runner has a newer checkout. `DATA_PRODUCER_PATHS`
in [the release module](../src/data/release.py) defines those sources.

`data/by-producer/<fingerprint>/manifest.json` selects the latest complete release
for that recipe. `data/manifest.json` is the global current pointer. Selection
captures one release ID, so later refreshes cannot change a plan's inputs.
Missing releases, incomplete publication, corruption, permission errors and
timeouts block submission. Schema-2 plans use `data-release-v1`. Retained
schema-1 plans can explicitly read `dataset-v1`. New publications use only the
canonical data release.

## First deployment and operator use

### Select or publish data

Check for an existing release from a checkout that contains the image's
source commit. Replace `BUCKET` and `FULL_IMAGE_SHA` with the training bucket
and the full source SHA of that image. Selection reads S3 and writes a local
report.

```bash
python -m src.orchestration.datasets select --bucket BUCKET --revision FULL_IMAGE_SHA --output dataset.json
```

If a matching release is available, use its `data_release` ID. If one is
missing, run [Refresh data splits in S3](../.github/workflows/refresh-splits.yml)
at a matching revision and wait for the sealed upload. The refresh regenerates
numerical splits, prepares native K/DST inputs and the archived evaluation
reference, and captures provider responses before sealing. Older images may
require a refresh at their historical revision.

For an operator-controlled local build, use a dedicated, clean checkout at
the producer revision with unpinned, local `data/raw` and `data/splits`
directories. The [producer](../src/data/build.py) writes and seals local files.

```bash
python -m src.data.build
```

The following [publication step](../src/orchestration/datasets.py) requires AWS
credentials and updates **both** the producer-specific and global pointers.
It rejects an absent or changed seal and checks the declared producer revision.
Record `data_release` from `dataset.json` for the snapshot build.

```bash
python -m src.orchestration.datasets publish --bucket BUCKET --revision HEAD --output dataset.json
```

### Bind code, data and job definitions

Manual [Batch](../.github/workflows/train-batch.yml) and
[EC2](../.github/workflows/train-ec2.yml) dispatches require `image_sha`, the
full 40-character Git SHA of an already-built training image. Only the direct
[Batch build-plan CLI](../src/orchestration/build_plan.py) can infer an omitted
`--code-sha` from the GPU image's full-SHA tag. It pins the job-definition
revisions before waiting for data and checks that selected image tags agree.

`python -m src.orchestration.build_plan` registers the actual image SHA's ancestry
from a full checkout, selects the matching canonical release, and writes a
content-addressed plan with code, data, producer, seed, positions, run ID,
publication intents/rollback epochs, and resolved Batch revision/image references.

| Batch worker input | Required agreement |
|---|---|
| `FF_BUILD_PLAN_ID`, `FF_TRAIN_GIT_SHA` | Same plan and source commit for full, NN, CPU and merge jobs |
| `FF_DATA_RELEASE`, `FF_DATASET_ID`, `FF_DATA_FORMAT` | The two IDs agree and the format matches the plan |
| `FF_TRAIN_IMAGE_ID` | Image selected for the [worker's role](../src/batch/launch.py). CPU and merge use the CPU definition, NN uses GPU, and full jobs follow position routing. |

Workers validate identity before computation, including the executable's
baked `.training-source-sha`. Batch uses full-SHA tags. Registry tag
immutability remains infrastructure policy.
EC2 resolves its selected tag to an immutable digest.

### Publish without a Batch plan

Standalone EC2 and local publication also pin canonical data.
`FF_LEGACY_RUN_ID` identifies the run without a Batch plan. Register the
executable source before direct operator publication.

```bash
python -m src.scripts.register_training_source --sha FULL_IMAGE_SHA --bucket BUCKET
```

The canonical `models` prefix accepts main's first-parent history. Branch
experiments use a separate model prefix. Nonpublishing ablations do not reserve
publication intents. Strict Batch CI requires a plan. EC2 passes its run
ID, source SHA, image digest and canonical data ID through training, collection
and cache construction. Warm hosts receive the same validated `ff-train` wrapper
as new bootstrap installations. Mutable historical inputs are only available
through explicit `FF_DATA_RELEASE=legacy`, never after a failed release lookup.
Generic launch/benchmark publication requires either a plan or an identified
standalone run and follows exact output receipts. Download-only use can retrieve
current approved models without attributing them to a newly submitted run.

## Provider response boundary

Provider captures record provider/version, effective request, retrieval time,
content digest, row count and observed/empty/unavailable status. These files are
part of the sealed raw inventory. Replay never contacts a provider on a cache
miss. Missing or corrupt responses fail verification. Older canonical
releases without captures can replay their sealed derived caches with historical
network fallback forbidden. The archived evaluation reference is taken from the
same release and stays frozen during historical serving builds.

`materialize_dataset` rejects symlinked destination roots. Canonical release
installation verifies the files and quarantines unlisted managed raw caches in
`data/raw/.quarantine/<release_id>/`. It leaves unrelated local files alone.
Hydration completes before consumers open either mounted directory. Live builders
use an isolated overlay and explicit source context for current observations.
They cannot modify or relabel the frozen historical release.

## Exact outputs and serving publication

After smoke validation the publisher claims a [receipt](../src/artifacts/receipts.py) under
`build-plans/<id>/artifacts/<position>.json`. The receipt records the exact object
key, SHA-256, size, smoke approval, intent and provenance. The first accepted
output wins before the model pointer changes. Retries and competing attempts
use that canonical output. Failed smoke candidates cannot claim a receipt.
The model pointer tracks subsequent promotion status.
Legacy publishing runs use exact source/position/run receipts under
`<prefix>/releases/v3/run-outputs/`. Artifact downloads and
benchmark aggregation in identified runs follow these receipts. Failed smoke
validation, missing receipts, wrong provenance or object corruption fail
verification. Another run's model cannot substitute for a missing output.

The Batch and EC2 training workflows require successful serving-cache builds
before ECS rollout. The data refresh workflow can finish after a failed cache
build. [Release advancement](../src/scripts/advance_data_release.py) still
requires a verified matching serving snapshot and a recoverable previous
generation. Without them, the current service stays in place. Check the rollout
result separately from the data upload.

Legacy-run cache builds pass `FF_BUILD_POSITIONS` for the trained subset and the
same source, image and run identity. A newer global model cannot stand in for
a missing or superseded output from that run.

### Bootstrap the first serving generation

[Infrastructure bootstrap](../infra/aws/bootstrap.sh) verifies both approved
models for all six positions and a complete serving generation before changing
AWS resources. The initialize-only seeder imports weights. After seeding,
run the [snapshot builder](../src/prediction/build_snapshot.py) in a dedicated
checkout with local data directories. This command installs the selected
release, downloads approved models and publishes a snapshot to S3. Supply
the canonical release ID for the deployed producer. A bucket alone selects
legacy inputs and cannot establish a pinned generation.

```bash
FF_MODEL_S3_BUCKET=BUCKET FF_DATA_RELEASE=RELEASE_ID FF_DEVICE=cpu \
  FF_ALLOW_RUNTIME_INFERENCE=1 python -m src.prediction.build_snapshot
```

The inference override applies only to this off-container build. Serving
workers hydrate a verified generation. See the [serving setup](../infra/aws/README.md)
and [ADR-0027](adr/0027-versioned-prediction-and-execution-contracts.md).

## Retention and migration boundaries

Use [model sync](../src/artifacts/model_sync.py) for approved model downloads
and [garbage collection](../src/artifacts/gc.py) for coordinated retention.
An identified run must resolve its own receipts. Unbound downloads may use
only approved generations.
Transport/control-plane changes run shared/serving tests as appropriate.
Numerical changes in `prediction`, `training`, `evaluation`, or shared/data code
retain six-position retraining and benchmark requirements. HTTP contracts do not
trigger numerical retraining. [Benchmark fingerprints](../src/scripts/bench_fingerprint.py)
use version 2 to cover the numerical packages.

Automatic producer-side retention remains suspended. The
[operator collector](../src/artifacts/gc.py) inventories unowned model-history
objects by default with a 24-hour grace period.

```bash
python -m src.artifacts.gc --bucket BUCKET --position QB --output gc-plan.json
```

Review the inventory before authorizing deletion. **Execution recomputes the
eligible set** under the manifest lock. It does not read the earlier report.

```bash
python -m src.artifacts.gc --bucket BUCKET --position QB --execute --output gc-result.json
```

Execution acquires a CAS lock without expiration. Publishers and manual promotion
reject a locked manifest. Publications captured before lock acquisition fail
their ETag precondition even after release because every manifest write has a unique
revision nonce. Eligible publishers must reread and revalidate before retrying.
The collector protects current/previous and approved pointers,
recent history, all retained receipts, models referenced by retained or pending
serving generations, and artifacts stamped with a build-plan or publication-intent
owner (including a delayed or interrupted receipt writer). Recent objects remain
within the grace period. Receipts, plans, datasets and plan-owned artifacts are
retained intentionally. Expiring retained plans is a separate operator policy.

While holding the collection lock, it conditionally removes eligible deletion
keys from manifest history before deleting their objects. A failed deletion may
leave unreferenced bytes for a later retry. Rollback listings retain only
referenced objects protected by that policy.

A normal exception releases only the collector's own unchanged lock. A process
crash or uncertain write can leave an auditable lock in the manifest. There is
no timeout-based lock stealing. After independently confirming the original
collector process has stopped, recover using its exact `gc_lock.owner` token.

```bash
python -m src.artifacts.gc --bucket BUCKET --position QB \
  --recover-lock OWNER_TOKEN --confirm-collector-stopped
```

Recovery during an active collector would violate exclusive ownership. The
command requires explicit confirmation and a matching token and conditionally
releases the lock. A conflicting manifest update is never overwritten.

Source ancestry rejects older-code publication, and the pre-training intent
sequence handles newer data/runs on the same code. Operator rollback has its own
epoch, separate from CAS/GC revisions. Retries retain their original rollback
barrier. Receipts identify each run's exact output independently of later global
promotions. Manifests/history use `<prefix>/releases/v3/<POSITION>/`, so queued
legacy writers cannot overwrite or collect their objects. Initial migration
copies retained legacy bytes after validating their source provenance. The
serving snapshot pointer remains a separate complete-release boundary.

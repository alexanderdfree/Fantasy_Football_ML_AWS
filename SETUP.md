# Setup

For a first local run, [install one environment](#install), [prepare the data](#first-time-data-pull-and-split),
[benchmark one position](#run-benchmarks), then [start Flask](#run-the-flask-app-locally).
For code-only changes you can go straight from installation to [unit tests](#run-tests)
or [lint](#lint). The [README](README.md) covers the models and evaluation.

## Prerequisites

- Git and Python 3.15 to match [CI](.github/workflows/tests.yml) and the
  [training image](src/batch/Dockerfile.train).
- Network access for the initial install and data pull. Allow space for the
  Python environment, several seasons of raw data, splits and fitted models.
- Node.js only for [frontend changes](#frontend-build-dashboard-ui).
- AWS credentials only for cloud operations such as downloading a published
  data release, uploading history or running managed training.

## Install

Run commands from the repository root. If you need a checkout, clone the
repository using its **Code** URL, then change into the new directory.

On macOS or Linux, create an environment and install the CPU development set.
For NVIDIA on Linux, substitute `requirements-gpu.txt` in the last command.
[Windows](#native-windows) and [WSL2](#wsl2) have separate commands below.

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Choose **one** manifest per environment. Both [requirements-dev.txt](requirements-dev.txt)
and [requirements-gpu.txt](requirements-gpu.txt) include the core dependencies,
PyTorch, Optuna, pytest and Ruff. The GPU set selects the CUDA wheel. With
`uv`, use `uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements-dev.txt`
to match CI's index selection. A plain `uv venv` may lack pip.

The manifests come from [pyproject.toml](pyproject.toml). After editing dependency
declarations, run `python -m src.packaging.dependencies` to regenerate them.
Use `python -m src.packaging.dependencies --check` to detect drift without writing.

## Apple Silicon (macOS) — OpenMP setup and optional MPS

After installing or upgrading packages, use the same interpreter as your tests
and training. PyTorch, scikit-learn and LightGBM can load different copies of
`libomp.dylib` and crash during OpenMP initialization.

```bash
brew install libomp
python scripts/fix_macos_openmp.py --apply
```

The [repair script](scripts/fix_macos_openmp.py) backs up bundled libraries in
`<environment>/.openmp-backups/`, points them to Homebrew's library and verifies
them in a fresh Python process. It rolls back if verification fails. Restart
existing Python processes afterwards. Omit `--apply` for a check, or use
`--library /absolute/path/to/libomp.dylib` to select a runtime. Repeat for each
environment. In a worktree, invoke a shared interpreter by absolute path. Avoid
symlinking `.venv` into a different checkout. See [LightGBM's OpenMP guidance](https://lightgbm.readthedocs.io/en/latest/FAQ.html#lightgbm-crashes-randomly-or-operating-system-hangs-during-or-after-running-lightgbm).

`auto` selects CPU on macOS. Apple MPS is opt-in via `--device mps` or
`FF_DEVICE=mps` for neural training. Classical models stay on the CPU.
To measure the difference after preparing data, run the same isolated baseline
on each device. These commands train real models and bypass result reuse.

```bash
time python -m src.tuning.ab_example --positions WR --only baseline --seeds 42 --fresh --device cpu
time python -m src.tuning.ab_example --positions WR --only baseline --seeds 42 --fresh --device mps
```

One seed checks execution. Use repeated measurements and verify the selected
device before drawing any performance conclusions. See the [platform guide](agent-guides/platform.md).

<a id="native-windows"></a>

## Windows 11 + NVIDIA GPU install (e.g. RTX 5080)

Install Python 3.15 with the Windows launcher and an NVIDIA driver supporting the
CUDA 13.2 build in [requirements-gpu.txt](requirements-gpu.txt). Run in PowerShell
from the repository root. For CPU only, substitute `requirements-dev.txt`.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-gpu.txt
```

If activation is blocked, call `.\.venv\Scripts\python.exe` directly in place of
`python`. In `cmd`, use `.venv\Scripts\activate.bat`. With `uv` on PowerShell,
install using `uv pip install --python .\.venv\Scripts\python.exe --index-strategy unsafe-best-match -r requirements-gpu.txt`.

**Set the following in every native Windows session before running the project.**
It prevents a Ridge-PCA crash (`0xC0000005`) in concurrent OpenBLAS calls.
The cap applies to CPU and GPU runs, including benchmarks and tuners.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
```

In `cmd` use `set OPENBLAS_NUM_THREADS=1`. For a CUDA installation on any
platform, check that the expected wheel and device are visible.

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA device')"
```

With `auto`, [device selection](src/shared/utils.py) uses CUDA when available.
On supported GPUs the default is FP32 with TF32 matmuls. `FF_AMP_DTYPE=fp16`
and `FF_AMP_DTYPE=bf16` are explicit overrides with hardware constraints.
Use `--device cuda` on the position pipeline to require CUDA.

### Use all 16 cores (performance)

For a single position on a 16-physical-core Windows machine, LightGBM can
use more than its [default one thread](src/shared/models.py) independently of
OpenBLAS. Choose a value based on physical cores. The Ridge search already
parallelizes over candidate alphas.

```powershell
$env:LGBM_N_JOBS = "16"
python -m src.qb.run_pipeline
Remove-Item Env:LGBM_N_JOBS
```

Run this only after [preparing data](#first-time-data-pull-and-split). Clear
`LGBM_N_JOBS` before tuning or running pytest so concurrent workers can share
cores. Keep `OPENBLAS_NUM_THREADS=1` set.

<a id="wsl2"></a>

## WSL2 (Linux on Windows) + RTX 5080

Create a Linux environment inside WSL2. Use the CUDA check above before
training. A Windows virtual environment cannot supply the Linux wheels.

```bash
uv venv --python 3.15
source .venv/bin/activate
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements-gpu.txt
```

For a many-core Linux or WSL2 machine, `source scripts/wsl-env.sh` defaults
OMP, MKL, OpenBLAS and NumExpr to one thread so parallel jobs avoid nested
thread pools. This is a throughput setting on Linux. The [script](scripts/wsl-env.sh)
also defaults `LGBM_N_JOBS` to 16. Existing nonempty values win. Adjust for
your host and `unset LGBM_N_JOBS` before running tuners or tests. Benchmark
history stays local unless you export `FF_MODEL_S3_BUCKET`. Use `--no-sync`
to skip uploads for a run when a bucket is configured.

### Parallel local training — all six positions at once

After data preparation, [benchmark](src/benchmarking/benchmark.py)
automatically distributes positions across workers on many-core CUDA hosts.
`-j N` controls concurrency and `--sequential` forces the in-process path.
The [Bash wrapper](scripts/train-local-parallel.sh) sources the WSL environment
and calls the parallel runner directly. Preview its plan first.

```bash
scripts/train-local-parallel.sh --dry-run
scripts/train-local-parallel.sh QB RB WR --no-sync
scripts/train-local-parallel.sh -j 4 --no-sync
```

The runner partitions cores, rebalances as workers finish and records logs
under `logs/`. Omit position names to run all six.

## First-time data pull and split

Choose one source for **both** `data/raw/` and `data/splits/`. Before writing,
check whether your worktree links them to another checkout. Both commands
below can replace files in the target directories. Use isolated directories
for a new build or a different release, and let the command finish before
starting any readers.

### Build locally without AWS

Start with clean, unpinned directories and the default `FF_CACHE_DIR`.

```bash
python -m src.data.build
```

The [producer](src/data/build.py) downloads historical sources, verifies
coverage, builds features with injury and roster context, writes
`train.parquet`, `val.parquet` and `test.parquet`, and prepares K, DST and
the shared evaluation reference. It seals the inputs in
`data/splits/release-inputs.json` without uploading them.
The [regression split](src/config.py) reserves 2012 for context, trains on
2013–2023 (2015–2023 for K), validates on 2024 and scores 2025.

### Reproduce a published release

With read access to the training bucket, set `S3_BUCKET` for this command
and use the [release downloader](src/data/release.py).
Add `--release <hash>` to select a specific release.

```bash
python -m src.data.release --bucket "${S3_BUCKET:?set the artifact bucket}"
```

The downloader verifies checksums and writes `data/raw/.release.json`.
Treat these inputs as immutable. If a required source is missing or incompatible,
select a compatible release or build in a fresh directory. Avoid mixing live
downloads with a pinned release. See [ADR-0026](docs/adr/0026-coherent-training-data-releases.md).

## Compare training policies

Keep the 2025 single-split benchmark for regression checks. For ordinary
experiments select a development season with `FF_DEVELOPMENT_SEASON` (2022 or
2023, default 2023). The NN and LightGBM search CLIs accept `--origin 2022`
or `--origin 2023`. For a scored year T, search uses only data through T−2.
Keep T−1 for selecting the final checkpoint or tree count. Both tuners isolate
resumed studies by data, development origin, split recipe, objective and seed
settings. Set the A/B year in the launcher environment. Earlier, unversioned
screen results cannot seed a new selection round. See
[ADR-0001](docs/adr/0001-temporal-split.md) for the different roles of these years.

Use a matching sealed data release. `python -m src.data.build` now prepares
the expert reference for every rolling origin (2022–2025). Rebuild or download
a matching release if your old one contains only 2025. The read-only preflight
checks all positions by default and exits 1 for incomplete coverage. ESPN lacks
projected field-goal yardage for K in 2022 and has an incomplete 2023 opener.
These gaps remain visible and cannot satisfy a gate requiring that cohort.
Check the complete subsets separately before running experiments.

```bash
python -m src.scripts.build_evaluation_reference --preflight --positions QB RB WR TE DST
python -m src.scripts.build_evaluation_reference --preflight --seasons 2024 2025
run=analysis_output/season-policy-01
python -m src.tuning.season_campaign development --output "$run" --dry-run
python -m src.tuning.season_campaign smoke --output "$run"
python -m src.tuning.season_campaign development --output "$run"
```

The smoke runs one real six-season refit cell. The default development grid has
108 cells across six positions, two scored seasons, three seeds and three
policies. `baseline` fits through T−2. `refit` includes T−1 after selection.
`refit6` limits each fit to its six most recent complete seasons, keeping older
feature context. Use `--positions QB` and `--seeds 42` consistently for a smaller
diagnostic. Limit concurrency with `--jobs`. Each cell has its own log and
prediction evidence. Development and confirmation use temporary model outputs.

Inspect `development.json` before choosing a candidate. Freeze one choice
once per directory and record the printed ID. The following example uses
`refit`; the other candidate is `refit6`.

```bash
python -m src.tuning.season_campaign freeze --candidate refit --output "$run"
python -m src.tuning.season_campaign confirmation --frozen-id "$FROZEN_ID" --output "$run"
```

Confirmation replays the same policy on 2024 and 2025. The paired report
uses the served model, equal season weights, PPR RMSE, MAE, bias and ranking
results. Inspect the raw season deltas, seed dispersion, week-block intervals
and `coverage_complete`. No command promotes a candidate. Existing
[repair requirements](todo/model-default-repair/README.md) remain separate.

To prepare a candidate for future forecasts only, run
`python -m src.tuning.season_campaign forward --frozen-id "$FROZEN_ID" --output "$run"`
after confirmation. It uses the first declared seed, selects on the last
completed season and refits through that season without a score frame.
For the offline upcoming builder, set `FF_FORWARD_MANIFEST` to the absolute path
of a trusted, complete six-position `forward.json` from this run. Keep the
manifest and its model files together at their original paths. Historical
evaluation continues to use its original model directories. Leave the variable
unset for the ordinary forecast path.

## Evaluate prospective forecasts

Record the serving policy ID from the first qualifying live archive before
outcomes are known. This `policy_id` binds the pregame implementation and
bundles. The campaign's `FROZEN_ID` identifies a separate training decision.
Keep an independent timestamped record of the choice. Use only
immutable live publications for that policy. The archive directory contains
the original content-addressed JSON records under the forecast archive prefix.
Final observations require `season`, `week`, `season_type` or `game_type`,
`position`, `team`, `player_id`, timezone-aware `kickoff`, nullable boolean
`played` and the observed raw target components. Include known nonparticipants.
Unknown availability and missing component observations must stay null.

```bash
python -m src.analysis.forecast_cutoffs --archive-dir analysis_output/forecast_archive \
  --season 2027 --policy-id "$POLICY_ID" --actuals analysis_output/final.parquet \
  --output analysis_output/forecast-cutoffs.json
```

This evaluates the latest eligible publication for each team-game at 48 hours,
24 hours, 90 minutes and strictly before kickoff. Report available forecasts,
nonparticipants, missed starters and missing observations alongside error.
Local snapshots and historical reconstructions cannot enter this record.

## Run benchmarks

Start with one position. A normal benchmark trains models and writes to
`{pos}/outputs/models/` under the working directory. For RB this is
`rb/outputs/models/`. **A repeat run can overwrite local models.** Use a
separate checkout if you need to preserve the current models.

```bash
python -m src.benchmarking.benchmark RB --no-sync
```

The [default selectors](agent-guides/modeling.md#training-selection-and-tuning)
use validation Full PPR RMSE for Ridge alphas, neural checkpoints and
LightGBM tree counts. Compare RMSE and MAE on the same scoring components
and player-weeks. Keep historical runs under their recorded settings.

Each run updates `benchmark_results.json` and writes
`benchmark_history/{run_id}.json` with the source revision, timestamp,
position configurations and metrics. To exercise the full dashboard, train
all six positions. For a walk-forward report, use `--rolling-origin`.
That mode trains into temporary directories and leaves the serving models alone.

```bash
python -m src.benchmarking.benchmark --no-sync
python -m src.benchmarking.benchmark QB RB WR --rolling-origin --no-sync
```

On native Windows, [parallel rolling-origin workers](src/benchmarking/parallel_train.py)
need permission to create a directory symlink. If that permission is unavailable,
use `python -m src.benchmarking.benchmark QB RB WR --rolling-origin --sequential --no-sync`.
The sequential path uses temporary output directories without the symlink.

**History publishing.** `--no-sync` skips the benchmark JSON upload while
keeping local outputs. To intentionally publish a run, configure
`FF_MODEL_S3_BUCKET` and AWS credentials and omit `--no-sync`. The mirror
writes metrics to `s3://<bucket>/<prefix>/benchmark_history/`, where
`FF_MODEL_S3_PREFIX` defaults to `models`. The website picks up history
at startup. This upload leaves deployed weights unchanged.

### Evaluation inputs

The [top-level benchmark metrics](src/shared/benchmark_utils.py) report errors
on each position's ordinary fantasy totals. For example, DST totals include
the points-allowed tier. The `results[].cohorts` entries in local, Batch and
rolling-origin reports use only components shared by forecasts and actuals.
They exclude that tier on both sides. Compare numbers on the same scoring basis.

Inspect [cohort status and sample counts](src/shared/evaluation_cohorts.py)
before interpreting the prior-season `elite_top24` results. The dashboard
also reports `weekly_depth_starters`. Missing components and all-zero provider
placeholders are unavailable. The secondary `weekly_reference_top24` uses
archived RotoWire projections for offense and DST and ESPN for K. Neither
this view nor season leaders carry a verdict. See [ADR-0024](docs/adr/0024-fair-comparison-and-evaluation-cohorts.md).

To inspect a separate reference build in an **unpinned scratch checkout**,
run the following. The default build checks every rolling origin before writing.
Use an explicit subset such as `--seasons 2024` for local diagnostics that may
contain incomplete slates. Replacing a sealed input invalidates its seal.

```bash
python -m src.scripts.build_evaluation_reference
python -m src.scripts.build_evaluation_reference --preflight  # reports both known K gaps
```

### Tuning and A/B experiments

Run from the repository root with the prepared inputs. For local work, leave
`S3_BUCKET` unset. The tuners can otherwise download a release and the
LightGBM tuner can upload results. Use the [A/B template](src/tuning/ab_example.py)
to preview an experiment, then smoke-test a single isolated cell.

```bash
python -m src.tuning.ab_example --list
python -m src.tuning.ab_example --positions RB --seeds 42 --only baseline --no-stacked-seeds --fresh
```

Eligible experiments reuse exact fits by default. `--fresh` bypasses fitted
results. For [fresh Batch A/B timings](agent-guides/experiments.md#exact-result-reuse)
also use a new run ID to avoid resuming S3 checkpoints. Full benchmarks train
fresh by default. See
[ADR-0030](docs/adr/0030-exact-experiment-result-reuse.md).

```bash
python -m src.tuning.tune_lgbm RB --n-trials 1 --seeds 42
python -m src.tuning.tune_lgbm RB --n-jobs 16
python -m src.tuning.tune_nn RB --n-trials 30 --n-jobs 2
```

- [LightGBM](src/tuning/tune_lgbm.py) defaults to seeds 42, 43 and 44.
  Its PPR RMSE studies separate seed lists, so a single-seed smoke stays
  separate. The local core pool leases threads to parallel trials. With
  `--no-core-pool` and `LGBM_N_JOBS` unset, each parallel trial uses one
  LightGBM thread.
- [NN tuning](src/tuning/tune_nn.py) optimizes validation PPR RMSE in separate
  studies for stacked and eager execution. On CUDA, QB/RB/WR/TE runs default to stacked
  seeds. Use `--stacked-seeds 0` for eager trials. Compare like regimes and
  recheck winners with eager production training. Use `--print-best` to inspect
  a matching study without adding trials.
- Review the tuning JSON under `benchmark_history/tuning/` and commit the
  record for runs you intend to retain. See the [experiments guide](agent-guides/experiments.md)
  for larger studies and validation.

## Run the Flask app locally

A [single-split benchmark](#run-benchmarks) at the repository root writes
`rb/outputs/models/` for RB. The [inference registry](src/shared/registry.py)
reads `src/rb/outputs/models/`. For a first run in a clean checkout, copy the
complete directory from the successful benchmark, including scalers and bundle
descriptors. Keep the matching data in place.

```bash
python -c "import shutil; shutil.copytree('rb/outputs/models', 'src/rb/outputs/models')"
```

This command refuses to overwrite an existing destination. For more positions,
substitute the lowercase position in both paths. If you already have served
models, preserve them before replacing a complete directory. Avoid mixing
files from different runs. For QB/RB/WR/TE, the optional [regeneration tool](src/scripts/regen_served_artifacts.py)
retrains and replaces the local serving directory, including its drift-check
metrics, with `python -m src.scripts.regen_served_artifacts --positions RB`.
K and DST require the directory copy or a separate model sync.

Start the development server from the repository root.

```bash
python -m src.serving.app
```

Open [the dashboard](http://127.0.0.1:5050/). After an RB benchmark, check
[RB predictions for Week 1](http://127.0.0.1:5050/api/predictions?position=RB&week=1)
for populated rows and inspect `degraded_positions`. `/health` can return 200
before any models have loaded. Prepare each remaining model directory for full coverage.

[Local Flask](src/serving/app.py) allows runtime inference by default. The
production image uses `FF_ALLOW_RUNTIME_INFERENCE=0` and requires a verified
snapshot generation built outside the server. See [ADR-0027](docs/adr/0027-versioned-prediction-and-execution-contracts.md).

## 2026 season tracker

Use the project Python environment with read access to the versioned production
feed. Set `AWS_DEFAULT_REGION` and `FF_MODEL_S3_BUCKET` to its region and bucket.
The model prefix defaults to `models`. To build and inspect the report locally
from the repository root, run

```bash
python -m src.analysis.season_accuracy
FF_MODEL_S3_BUCKET="" FF_ALLOW_RUNTIME_INFERENCE=0 python -m src.serving.app
```

Open [the tracker](http://127.0.0.1:5050/#season-accuracy). The first command
reads version metadata and downloads one copy of each selected forecast from
S3. It obtains completed games and observed stats from nflverse. It writes only
`data/serving_cache/season_accuracy_2026.json` by default. Use `--audit PATH` for
an optional local Parquet of the player-level joins, including S3 version IDs.
Keep both files outside Git. Clearing the bucket for the second command selects
the local report. Other pages may require their own historical snapshot.

See the [refresh and recovery notes](agent-guides/operations.md#2026-season-tracker)
before using the separate publication option.

## Frontend build (dashboard UI)

To explore the dashboard with synthetic data, open `src/serving/templates/index.html`
from disk. See [Offline preview](src/serving/frontend/README.md#offline-preview)
for the portable HTML export.

Edit [the React sources](src/serving/frontend/). Use Node.js 26 to match
[CI](.github/workflows/tests.yml). From the repository root, install after
dependency changes, run the frontend unit tests and rebuild.

```bash
npm ci --prefix src/serving/frontend
npm run test:unit --prefix src/serving/frontend
npm run build --prefix src/serving/frontend
```

For development, `npm run watch --prefix src/serving/frontend` rebuilds on
save. Commit the generated `src/serving/static/js/app.js` with the source
change. Never edit the bundle directly. CI verifies it by rebuilding.
See the [frontend guide](src/serving/frontend/README.md) for development commands.
[Shared controls](src/serving/frontend/src/components/) use the
[prediction filters and ordering](src/serving/frontend/src/lib/predictionFilters.js). Chart.js stays
vendored separately. Serving and Python tests use the committed bundle.

## Run tests

From the project root, preview or run the checks for your changes.

```bash
python -m src.scripts.local_checks --dry-run
python -m src.scripts.local_checks
python -m src.scripts.local_checks --full
```

The [local runner](src/scripts/local_checks.py) runs Ruff first, stops on
failure and prints elapsed times. It uses the [CI test selector](src/scripts/scope_positions.py)
for commits since the merge base with `origin/main` (override with `--base REF`),
staged and unstaged edits, and untracked files. It runs the selected **unit**
tests together and reports the 25 slowest durations. A position change selects
that position. Shared model code, unknown paths, a clean tree or `--full`
select every Python unit test. Documentation changes usually need
only Ruff. Agent guidance also gets link and metadata checks.

Frontend source or bundle changes run Node unit tests. Contract changes
check the generated API file and run the wire contract tests. If Git cannot
resolve the base or list changes, the runner includes all of these checks.
Follow the [frontend build steps](#frontend-build-dashboard-ui) for bundle changes.

Use this for iteration. The pre-PR gate still requires the full unit suite
and applicable benchmark evidence. For targeted tests or the full suite,
run pytest directly. Run [data preparation](#first-time-data-pull-and-split)
before the full suite so tests requiring real splits can execute.

```bash
python -m pytest tests/rb/ -m unit
python -m pytest -m unit
python -m pytest
```

[pytest configuration](pyproject.toml) defines markers (including `exclusive`
and `deadline` for serial lanes) and enables xdist with `-n auto --dist=loadfile`.
A single local file or test ID runs in process because only one worker could
run that file. A numeric `-n` or `PYTEST_XDIST_AUTO_NUM_WORKERS` overrides this
choice. In a shared Bash environment, use `scripts/pytest-fair.sh -m unit` for
CPU sharing via systemd when available (or `--balanced` / `make unit` for
duration-balanced file sharding via [unit_tests.py](scripts/validation/unit_tests.py)).
The wrapper falls back to plain pytest elsewhere.

## Lint

```bash
uv sync --locked --group dev
make check
```

Individual targets in [Makefile](Makefile) run `make lint` (Ruff, `zizmor`,
`actionlint`, `shellcheck`, `hadolint`, `cfn-lint`, `deptry`, `vulture`),
`make docs`, `make typecheck`, `make image-package-check`, and `make infra-check`.

## Train in the cloud (owner only)

Automatic training follows a successful [training image build](.github/workflows/batch-image.yml)
on `main` when [scope detection](src/scripts/scope_positions.py) selects positions.
Configure the [artifact bucket](agent-guides/operations.md#private-deployment-configuration)
as the `S3_BUCKET` repository secret before running these workflows. Check the
current repository variables before choosing an operator runbook.

| Variable | Routing |
|---|---|
| `BATCH_ACTIVE=true` | [Batch workflow](.github/workflows/train-batch.yml) with a diversified Spot GPU pool. See the [Batch runbook](infra/batch/README.md). |
| `BATCH_SPLIT_ACTIVE=true` | Within Batch, split NN and CPU jobs feed a merge job. Otherwise each selected position uses a monolithic job. |
| `BATCH_ACTIVE` unset or false | [EC2 rollback workflow](.github/workflows/train-ec2.yml) on the warm host. See the [EC2 runbook](infra/ec2/README.md). |

Manual dispatch bypasses backend selection on either workflow. It requires
`image_sha`, the full 40-character source SHA of an existing training image,
and can publish artifacts and trigger an ECS rollout. Verify the selected
image, data release and position scope before dispatch. See
[training build plans](docs/training-build-plans.md).

## Sync agent auto-memory across machines (owner only)

Keep credentials and personal memory outside Git. The optional
[sync script](scripts/agent-memory-sync.sh) uses a private S3 bucket and
separate prefixes. Check the local directories with
`scripts/agent-memory-sync.sh all path` before enabling sync. In particular,
Codex sync uses the global `$CODEX_HOME/memories` directory, which may contain
other projects' data. Check the actual runtime location before relying on it.

| Provider | Local tree | Default key under the bucket |
|---|---|---|
| Claude | `~/.claude/projects/<slug>/memory/` | `claude-memory/<repo>/memory/` |
| Codex | `${CODEX_HOME:-~/.codex}/memories/` | `codex-memory/<repo>/memories/` |
| Gemini | `~/.gemini/tmp/<project>/memory/` or `GEMINI_MEMORY_DIR` | `gemini-memory/<repo>/memory/` |

Keep transcripts, runtime databases and credentials outside these trees.
To enable transfers, export `FF_MEMORY_S3_BUCKET` with the name of a private
bucket you control. Without it, the sync commands and hooks skip all transfers,
even if AWS credentials or a model bucket are configured.
The script syncs directory contents with specific exclusions, without a file
extension allowlist. A dry run transfers no files but can create local directories.

```bash
scripts/agent-memory-sync.sh all status       # preview transfers in both directions
scripts/agent-memory-sync.sh claude pull      # S3 -> local Claude memory
scripts/agent-memory-sync.sh codex pull       # S3 -> local Codex memories
scripts/agent-memory-sync.sh gemini pull      # S3 -> local Gemini memory
scripts/agent-memory-sync.sh all push         # local -> S3 for configured trees
```

- `status` previews transfers in both directions. Sync can replace matching
  files. `--prune` also deletes destination-only
  files, so preview with `--dry-run` first and reserve deletion for explicit
  mirror requests.
- Set `FF_CLAUDE_MEMORY_S3_PREFIX`, `FF_CODEX_MEMORY_S3_PREFIX` or
  `FF_GEMINI_MEMORY_S3_PREFIX` to override a prefix. `FF_MEMORY_S3_PREFIX`
  remains a Claude-only alias. Without the AWS CLI or detected credentials,
  sync skips transfers. Check the log for warnings even when the script exits
  successfully.
- When enabled, session-start hooks pull the provider's memory. Stop or
  session-end hooks push all three trees if present. Claude's generated
  `MEMORY.md` is excluded. Its [index builder](scripts/memory_index.py)
  uses topic `index_line` metadata. For an initial pull during setup, pass
  `--with-memory-sync` to `scripts/bootstrap-claude-wsl.sh` or
  `scripts/bootstrap-codex-local.sh`.
- Follow the active provider's [memory policy](agent-guides/context-maintenance.md#memory).
  Keep durable project knowledge in [topic guides](agent-guides/README.md)
  and [architecture decisions](docs/ARCHITECTURE.md).

## Bootstrap Codex local prompts (owner only)

Review project hooks in `/hooks` before trusting them. Start a session through
the [fresh-worktree launcher](agent-guides/providers/codex.md#fresh-worktree-launcher).

```bash
scripts/codex-fresh-worktree.sh
```

The launcher can link ignored data from the main checkout. Verify those paths
before a data rebuild. Session-start hooks cannot change the current working
directory or persist shell exports, so select your Python environment separately.

Repository skills live under [.agents/skills/](.agents/skills/) and use
[shared workflows](agent-workflows/). To install or refresh the optional
[legacy prompt aliases](agent-guides/providers/codex.md#skills-and-slash-prompts),
run `scripts/bootstrap-codex-local.sh` and restart Codex. This copies the
[templates](.codex/prompts/) into `$CODEX_HOME/prompts/` (default
`~/.codex/prompts/`), replacing same-named local copies.

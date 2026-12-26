# ADR-0008: Two Docker images

**Status:** Accepted

**Decision.** Build the dashboard and training runtime as separate images.

- The [Flask image](../../Dockerfile) uses `python:3.15-slim` and
  [serving dependencies](../../requirements-serving.txt). In production,
  `FF_ALLOW_RUNTIME_INFERENCE=0` makes workers serve verified predictions
  built outside ECS. The build runs an [artifact-backed API probe](../../scripts/check-serving-runtime.py)
  that also checks for unwanted ML dependencies.
- The [training Dockerfile](../../src/batch/Dockerfile.train) serves Batch and the
  EC2 rollback host with Python 3.15. GPU workers use the CUDA base. An optional CPU build uses
  Ubuntu and the CPU PyTorch wheel for the CPU and merge branches. Both variants
  record the full source SHA and run `src.batch.train`. Batch pins a definition
  for each role. EC2 retains the GPU image.

**Context.** Fitting and offline prediction need numerical libraries,
model loaders and provider adapters. HTTP requests only need published data.
Bundling the GPU stack with Flask would increase image size and couple every
dashboard release to the training environment. [ADR-0027](0027-versioned-prediction-and-execution-contracts.md)
defines the runtime boundary.

**Options considered.** Size estimates describe the original comparison.

| Option | Image sizes | Training setup | Ops |
|---|---|---|---|
| One shared image | ~5–6 GB | Easy | Slow ECS deploys |
| Two images (chosen) | 150 MB + 5–6 GB | Explicit split | Two pipelines |
| Multi-stage build | Smaller, but fragile | Complex | Debug-hostile |

**Chosen rationale.** Independent builds let serving and training change at
different rates. Both Dockerfiles copy `src/` with distinct ignore rules.
The [root ignore file](../../.dockerignore) excludes `src/batch/`, tuning,
analysis and benchmarking from serving. The [training override](../../src/batch/Dockerfile.train.dockerignore)
includes the source tree, including serving code, while excluding tests and
bytecode. The installed dependencies and entrypoints determine each runtime.

**Rejected alternative.** The original decision (`0e814a1`) favored separate
Dockerfiles over shared build stages to simplify reproducing a Batch failure
locally using the exact training image.

## Changelog

- 2026-12-26 · Move serving, maintenance and training to Python 3.15 and
  uv 0.14.0. The CUDA base ships an older system Python, so uv installs
  CPython and its headers under `/opt/python` and creates the training
  environment at `/opt/venv`. Serving still excludes the ML dependencies.

- **2026-12-26** — Separate PyTorch and common dependency layers. Keep the
  [CPU variant](../../infra/batch/RESOURCES.md) opt-in and gate registration on
  all enabled builds. Image repositories differ by role, source SHA must match.

- **2026-09-10** — Align serving, local CPU/GPU, and Batch on Torch 2.14.0;
  retain CUDA 13.0 for GPU wheels and update both images to uv 0.12.12.
  The serving install now gives the CPU index priority over PyPI, matching
  the local CPU requirements. NumPy 2.5.3 is resolvable with Numba 0.67.0
  and llvmlite 0.49.0, so the old NumPy hold is removed. Torch 2.14 changes
  clamp gradients at exact boundaries; training results require a new
  baseline rather than an assumption of numerical identity.
- **2026-06-30** — Training image bumped **cu126 → cu130** (`torch==2.12.0+cu126` → `2.12.1+cu130`, base → `nvidia/cuda:13.0.3-base-ubuntu24.04`) on the 2026-06-22 T4 retirement, matching the cross-platform cu130 standardization (ADR-0017). The 2026-06-07 conda→slim history below stands; this is a later wheel/base bump only. Deterministic Ridge MAE stays byte-identical; NN/attn rows rebaseline within single-seed noise.
- **2026-06-07** — Training image base slimmed from the conda `pytorch/pytorch:2.12.0-cuda12.6-cudnn9-runtime` (~3.7 GB compressed) to `nvidia/cuda:12.6.3-base-ubuntu24.04` (~86 MB) + a pip `torch==2.12.0+cu126` wheel, to shrink the Spot cold-start image pull. The two-images decision is unchanged (the inference image is untouched); only the training base packaging changed. torch version is held identical, so deterministic Ridge MAE stays byte-identical and NN/attn rows rebaseline within single-seed noise. Full rationale + validation notes in [ADR-0013](0013-spot-fan-out-via-aws-batch.md)'s changelog and [docs/batch_design.md](../batch_design.md) §"Cold-start optimization" 2d.

# Platform policy

## Platform & hardware targets (autodetect, then optimize per-arch)

Support every target through autodetection and explicit overrides.
[ADR-0017](../docs/adr/0017-platform-autodetection-per-arch-optimization-policy.md)
records the decisions and measurements. Check live infrastructure for deployed
hardware and quotas.

| Environment | Capability / constraint |
|---|---|
| Apple Silicon macOS | CPU by default, Apple MPS by explicit request |
| Native Windows, RTX 5080 / sm_120 | `OPENBLAS_NUM_THREADS=1` required for correctness on the 16-core 9950X3D host |
| WSL2, RTX 5080 / sm_120 | Linux BLAS throughput limits in [wsl-env.sh](../scripts/wsl-env.sh) |
| AWS g4dn / T4 / sm_75 | Retired rollback target. Keep defensive FP16-only AMP support. No BF16, TF32 or graphs. |
| AWS g6 / L4 / sm_89 and g5 / A10G / sm_86 | Both support BF16, TF32 and CUDA graphs. See [Batch setup](../infra/batch/setup.sh). |

## Device and dtype policy

- `detect_platform()` reports the best available accelerator. Use
  `run_pipeline --device` or `FF_DEVICE` for execution. `auto` selects CUDA
  when available and CPU otherwise, even when detection reports Apple MPS.
- Default training uses FP32 storage plus TF32 matmuls on supported CUDA
  hardware and pure FP32 elsewhere. In deterministic mode, `_nn_device()`
  skips enabling TF32 and disables cuDNN benchmarking. Check the effective
  precision when comparing runs in a reused process.
- `FF_AMP_DTYPE=fp16` opts into FP16 with GradScaler. `bf16` requires sm_80+
  and falls back to FP16 on T4. Verify kernel support even when `autocast`
  accepts the argument. Changing the default requires evidence of benchmark
  comparability across platforms.
- Apple MPS (`FF_DEVICE=mps`) needs a Mac default-vs-MPS A/B before promotion.
  Constraints include unproven speedup for this small model, loss of CPU/CI
  byte identity and silent operation fallback. NVIDIA MPS is a separate
  Linux process-sharing mechanism for explicit offline tuning profiles.
- Native Windows requires `OPENBLAS_NUM_THREADS=1` to avoid Ridge-PCA
  alpha-CV `0xC0000005` crashes. WSL2/Linux/macOS thread caps are for throughput.
  Use `detect_platform().is_wsl` to distinguish Windows from WSL2.
- Apply per-architecture speed changes without silently changing model numerics.
  Execute changed GPU paths using [GPU validation](validation.md#gpu-and-batch-validation).
  Shared paths can trigger six-position retraining. Inspect
  [scope_positions.py](../src/scripts/scope_positions.py). A no-op claim follows
  [production validation](validation.md#production-path). Only the
  [docs-only contract](delivery.md#docs-only-exception) can exempt wholly
  non-behavioral changes. The `training-skipped:` marker was retired in PR #1542.

## CUDA graph comparability

Separate **seed stacking** from **graph capture**. Production uses the
unstacked trainer, which can replay CUDA graphs on sm_80+. CPU, Apple MPS,
T4 and the nested attention model skip capture. Check the training log to
confirm which stage actually engaged.

| Override | Effect |
|---|---|
| `FF_CUDA_GRAPH=0` | Disable all graph capture for a graph-off comparison. `false`, `no` and `off` also work. |
| `FF_CUDA_GRAPH_FULL=0` | Disable full-step and optimizer capture, leaving model-only capture eligible. |
| `FF_CUDA_GRAPH_OPT=0` | Disable optimizer capture alone. This stage needs full-step capture, fixed GPU-resident batches, a fused capturable optimizer, a per-epoch scheduler and AMP off. |

In the measured FP32+TF32 regime, individual steps were bit-exact. Graph
warmup can still advance the dropout RNG. Zero dropout removed the difference
in that experiment. **Opt-in FP16+GradScaler is the owner-approved exception.**
Its multi-step trajectory drift requires a graphed baseline for graphed
results. Do not generalize this exception to arbitrary dtype changes.

Capture variants, historical speed measurements, default promotions and the
retained investigation knobs (`FF_NN_NORM`, `FF_FORCE_DROPOUT_ZERO`,
`FF_NN_FIXED_EPOCHS`) are recorded in [the GPU investigation](../todo/gpu_launch_bound_levers.md)
and [ADR-0017's changelog](../docs/adr/0017-platform-autodetection-per-arch-optimization-policy.md#changelog).
Stacked/tuning regimes have separate [execution constraints](stop-rules.md#gpu-execution).

## Primitives

Check these implementations before stating defaults.

| Concern | Canonical implementation |
|---|---|
| Capability report | [platform_detect.py](../src/shared/platform_detect.py) reports backend, GPU name and capability, BF16 support, OS, WSL, CPU count and recommended wheel. |
| Device and dtype | [utils.py](../src/shared/utils.py) defines `requested_device`, `cuda_enabled`, `mps_enabled`, `amp_dtype`, `requested_amp_dtype` and `cuda_graph_enabled`. |
| Device, compile and TF32 | [pipeline.py](../src/shared/pipeline.py) uses `_nn_device` and `_maybe_compile`. `FF_COMPILE` is opt-in on sm_80+ after the [T4 regression](../docs/adr/0012-training-step-perf-composition.md). |
| Residency, AMP and graphs | [training.py](../src/shared/training.py) implements `_gpu_resident_device`, `_autocast` and `_maybe_graph_model`. Residency and AMP require CUDA. Apple MPS and CPU use DataLoader and FP32. |
| CPU threads | [models.py](../src/shared/models.py) reads `LGBM_N_JOBS` in `_lgbm_n_jobs`. [tune_lgbm.py](../src/tuning/tune_lgbm.py) sets parallel trials in `_default_n_jobs`. |

## Wheel selection

The GPU manifests select Torch 2.16 with CUDA 13.2. NVIDIA's
[minor version compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
requires at least driver branch 580 for CUDA 13.x. Use a driver with native
13.2 support when compiling PTX. Pre-Turing GPUs need a legacy Torch release.

CUDA architecture coverage depends on the selected wheel build. Check its
index and supported architectures before inferring GPU support from a PyTorch
version. Change pins in [pyproject.toml](../pyproject.toml) and regenerate
the [CPU development](../requirements-dev.txt), [GPU](../requirements-gpu.txt)
and [Batch](../src/batch/requirements.txt) manifests with
`python -m src.packaging.dependencies`. Add `--check` to verify without
writing. [Dockerfile.train](../src/batch/Dockerfile.train) installs the Batch
manifest. Follow [SETUP.md](../SETUP.md) for installation and CPU/BLAS commands.

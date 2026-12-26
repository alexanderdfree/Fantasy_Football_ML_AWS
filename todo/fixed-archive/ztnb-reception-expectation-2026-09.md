### [FIXED] Gated hurdle head reported the untruncated NB mean as the reception expectation

**Status, 2026-09-24: correctness delivery, technical checks required.**
Isolated from #1575 as #1608. The owner explicitly superseded the former
metrics-only hold: repair the mathematically incorrect expectation even when
historical forecast errors worsen. New fits default to
`nn_correct_ztnb_mean=True`; old checkpoints preserve their saved meaning.
Numerical/gradient checks, checkpoint/warm-start compatibility, saved inference
parity, integrated #1613 checks and current CI/review remain required. The
measured regressions below remain historical evidence, not an accuracy claim.

**File(s):** `src/shared/neural_net.py` (`ztnb2_conditional_mean`, `GatedHead`
version buffer + legacy-compatible load, corrected forward expectation,
`load_warm_start_state`), `src/shared/position_config.py`,
`src/shared/position_pipeline.py` (runtime `nn_correct_ztnb_mean`),
`src/shared/position_config.py::attention_kwargs` (shared training and
inference settings), `src/shared/pipeline.py` (the unified attention warm
start after #1682), `src/scripts/feature_manifest.py`,
`src/tuning/ab_inheritance_reception.py` (`legacy` vs `expectation_only` arms),
`tests/shared/test_ztnb_reception_expectation.py`.

**What:** The RB/WR/TE attention `receptions` head is a hurdle: a BCE gate on
`y > 0` plus a zero-truncated NB-2 likelihood on the positives
(`hurdle_negbin`). The value branch fits the **untruncated** NB-2 mean `mu`,
but the reported expectation was `sigmoid(gate) * mu`, omitting the truncation
normalisation `1 / (1 - P_NB(0))`. With `mu=1`, `alpha=1` and `gate=0.75` the
fitted distribution's expectation is 1.50; the head reported 0.75.

**Fix:** Report `sigmoid(gate) * mu / (1 - P_NB(0))` using the shared count
probability primitives and log-domain arithmetic in at least FP32
(`ztnb2_conditional_mean`), gated by
`GatedHead(correct_ztnb_mean=...)`. Each gated head persists a
`_ztnb_mean_version` buffer: absent/0 keeps the legacy law on load (old
artifacts are not reinterpreted, and re-save as version 0), 1 enables the
corrected mean, any other value fails loudly. The forward branches on the
load-time Python flag, never on a device `.item()`, so CUDA-graph capture and
stacked (`vmap`) training keep working. Warm starts (`load_warm_start_state`)
reuse legacy weights but keep the new fit's requested mode. The factory wires
the correction only where `head_losses[name] == "hurdle_negbin"`; serving
rebuilds from the same `head_losses` / `correct_ztnb_mean` served kwargs. Other
loss families, gated TD outputs and target/loss-weight definitions are
unchanged; the base NN has no gated head and is byte-identical.

**Technical recheck, 2026-09-24:** The rebased implementation depends on #1613's
shared `count_math` primitives. It avoids both `exp(log_alpha)` overflow and
cancellation of the small-product dispersion gradient. The corrected forward
adds `logsigmoid(gate)` before exponentiating, so an unrepresentable conditional
mean cannot overflow a representable gate-weighted forecast. The legacy forward
path remains unchanged. Six new independent numerical/dtype regressions failed
against the original helper; a separate gate-weighted overflow regression
failed before the final forward change. The updated checks compare means and
gradients with a 120-digit Decimal reference, preserve the widest floating
input dtype, and exercise large-dispersion/small-rate cases.

The focused no-fit suite passed 259 checks: expectation math, model primitives,
factory/serving configuration, and feature-manifest contracts. All six actual
factory architectures have per-output disk-save/load parity with serving
constructors, including nested K. Legacy checkpoints without a version reload
and re-save as legacy; warm starts with and without a stored legacy marker keep
the new fit's requested mode. This is unfitted numerical/compatibility evidence,
not a current production-fit or forecast-accuracy result. Trainer calls,
estimator/scaler fitting, optimizer steps and network I/O were blocked locally.
The one native-CUDA check was skipped locally: it explicitly places inputs and
heads on CUDA and checks independent mean/gradient references, CUDA-graph replay
under changed parameters, and stacked `vmap` gradients. It must execute without
a skip on AWS before claiming GPU validation. Full Ruff lint/format and diff
checks passed. Integrated Batch and current PR CI/review remain separate gates.

The included eager A/B observer now checks each saved marker against its
target's loss family (corrected receptions and unchanged TD gates), preserves
certified pre-imputation actuals/missingness through `comparison_actuals`, and
declares `SUPPORTS_STACKED=False` because it needs the saved per-head attention
artifacts that stacked execution does not produce. Focused no-fit tests exercise
real production gate maps, reject missing/wrong markers, keep missing actuals
fail-closed, and verify CUDA auto-mode selects the eager harness path.

**Rebase onto #1589 (source `e7be5987`).** Replaying an exact fit skips trainer
seeding. The observer uses the cell's declared seed for its filenames and
results, records reuse and cohort status, and always reloads the saved models
for parity. Use `--fresh` to require new fits as well. The CPU ensemble checks
exercise both hurdle families using integer counts and the TE attention
learning rate of 0.001 for gated paths. On Apple Silicon with PyTorch 2.14
and the earlier synthetic rate of 0.01, the Poisson case passed the clipped
gradient comparison but failed the post-Adam parameter check on
`history_norms.0.weight`. After two epochs one of 24 gate logits differed by
0.00085047, beyond the absolute 0.0005 plus 1% relative tolerance. Adam can
amplify small differences between stacked and individual FP32 reductions.
The tests keep the same tolerances and require bitwise equality on the
original injected-gradient schedule (0.003, 0.001, 0.0005). A separate
exploratory run prepending 0.01 to that schedule also failed bitwise equality
on `heads.b.0.bias`. No trajectory parity at 0.01 is claimed.

**Conditional diagnostics (`1e15c21a`).** The corrected forecast still fed
the untruncated rate to positive-only MAE and RMSE. With a rate and dispersion
of one, a positive observation of two incorrectly scored an error of one.
Corrected heads now emit `*_value_conditional_mean` during evaluation.
`src/shared/evaluation.py` uses it for both fresh and replayed predictions.
The likelihood keeps `*_value_mu`, and unversioned checkpoints, version zero
and ordinary TD gates retain their historical diagnostics.

**Measured regression (dated evidence underlying the former hold):**

- WR, 3 seeds (42/123/7), NVIDIA L4 FP32/TF32, CUDA graphs, 2025 test season,
  `expectation_only` arm (Δ = variant − legacy, mean ± sd; negative is
  better): attention ΔMAE **+0.0698 ± 0.0165** (3/3 seeds worse), ΔRMSE
  +0.0027 ± 0.0059, Δbias **+0.1994 ± 0.0834** (3/3); base NN exactly 0.0000
  (no gated head). Archived pregame top-24 (n=432): ΔMAE −0.0080 ± 0.0187,
  ΔRMSE +0.0060 ± 0.0164; inheritor cohort (n=92): ΔMAE +0.0009 ± 0.0054.
  Source: `s3://__S3_BUCKET__/ab_runs/wr-components-20260911/`
  (image `40469debf92297780a5523d8f868ccbc4decc733`, inference parity 0.0 in
  every cell).
- CPU cross-position, eager FP32, 3 seeds, `expectation_only` attention ΔMAE:
  RB +0.0368 ± 0.0157, TE +0.0389 ± 0.0141, WR +0.0827 ± 0.0110; base NN
  exactly 0.0 in every cell (`benchmark_history/ablations/inheritance_reception_cpu_1b29796b.json`
  on `origin/codex/fix-inheritance-reception`; the paired metrics are
  summarised in the [validation record](../inheritance-reception-fix-validation.md)).
- The 2026-09-17 repair campaign (`todo/model-default-repair/results.md`)
  kept this correction enabled across its 36 WR weight-screen cells and 18
  numerical-correction cells; none passed the gate.

**Original validation (2026-09-18 source, not the rebased/integrated head):**
unit tests compare the conditional mean against SciPy's NB
survival function across `(mu, alpha)` pairs down to `mu=1e-5` with finite,
positive gradients; FP16/BF16 inputs are promoted to FP32; the reported
expectation equals the fitted probability mass; a saved corrected head reloads
corrected, a legacy state dict (no buffer) reloads legacy and re-saves as
version 0, versions 99/0.5 are rejected; a warm start keeps the requested mode
in both directions; all six factory/serving configurations agree (RB/WR/TE
correct only `receptions`, QB/DST none, K nested); stacked forward and
gradients work. Containment benchmark (RB/K, CPU eager, seed 42, no thread
caps, `benchmark_history/2026-09-18T08-58-33_4c0994f1.json` vs the
`origin/main` 12da0f92 baseline, 76 artifact files): K fitted state and every
metric row identical (49/49 attention + 30/30 base-NN tensors, scalers, Ridge,
LightGBM); RB Ridge/LightGBM/base NN (38/38 tensors) identical; the RB
attention checkpoint's 79 shared tensors are bit-identical with only the three
new `_ztnb_mean_version` buffers (`receptions`=1, TD heads=0), so the training
trajectory did not move and the delta is purely the corrected reported
expectation: attention MAE 3.806 → 3.844, RMSE 5.818 → 5.775, `receptions`
MAE 0.913 → 0.942 (single seed, CPU, not evidence; direction matches the
3-seed CPU RB result above).

**Lesson:** A distribution's latent rate is not necessarily its reported mean;
verify output expectations against probability mass and preserve semantics in
the model artifact. Correctness and metric improvement are separate claims:
the gate and rate were co-trained under the legacy reporting, so the corrected
expectation shifts the attention forecast upward (positive bias). Disclose that
effect while validating the correction's technical integrity; optional tuning
and accuracy promotion retain their own gates.

## Positive-count diagnostics after integration

A small gate can keep the forecast finite when its conditional mean exceeds
FP32. At the NumPy reporting boundary, recompute an overflowing conditional
mean from its original parameters in CPU FP64. Accumulate the diagnostic
errors in FP64 and scale extreme residuals before squaring. This leaves the
training graph and the reported gate-weighted forecast unchanged.

For low zero probability the log survival expression now preserves the small
dispersion gradient. Eager and stacked reporting use the same conversion.
Extreme marginal predictions also need wider host-side error reductions for
checkpoint selection. The output law follows the effective loss after Poisson
overrides. RB, WR and TE start fresh tuning studies under ADR-0015, so a
completed legacy trial cannot satisfy the new trial budget. The reception
experiment checks its supported positions before submission, imports training
dependencies in the worker and reloads artifacts on the cell's device.

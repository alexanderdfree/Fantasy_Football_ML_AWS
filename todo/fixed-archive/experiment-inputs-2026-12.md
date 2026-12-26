### [FIXED] Experiment reuse missed runtime replacements and leaked command settings

**Files** — `src/training/reuse_identity.py` and the four analysis commands
`artifact_eval`, `attn_weekly_accuracy`, `cohort_analysis` and
`tier_expert_comparison` (64cdb5cd).

**What** — A trainer replaced with a runtime partial escaped the callable
scan. A small RB run reused identical predictions after the replacement's
scale doubled. A fresh run correctly doubled those predictions. Also,
`--fresh` changed later calls in the same interpreter.

**Fix** — Execute unsupported runtime callables and rebound estimator classes afresh, while retaining
ordinary and recipe-bound reuse. Restore the previous environment on success
and failure. Include the position bound to the shared receiver feature builder
in both the fit and prepared-frame identities (`src/shared/feature_cache.py`,
85d44c2d). The regression test checks the actual WR and TE columns on memory
and disk cache reads after the binding changes.

The coverage-enabled run also showed a false miss on the first receiver call.
The preparation cache now uses the fit cache's semantic code identity instead
of the interpreter's serialized code representation (e604ef66). Both receiver
tests restored their original disk hits with coverage enabled.

Review reproduced the collision with a generated class exported under the
original estimator name. Validate the declaring import against its actual
exporter and the defining module before admitting an imported class to
reuse.

**Lesson** — Test a changed callback against a forced fresh result as well
as checking a cache hit.

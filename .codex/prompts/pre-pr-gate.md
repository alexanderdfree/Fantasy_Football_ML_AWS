---
description: Verify the repo's deterministic checks for gh pr create
argument-hint: '[BASE=origin/main]'
---

Use `BASE` if supplied, otherwise `origin/main`. Verify any `[docs-only]` tag
against the entire diff and the exception in `agent-guides/delivery.md`.
Resolve an invalid tag before opening a PR.

When opening a PR with a trusted, active Codex pre-PR hook, working `jq`
and the same base, let the hook run Ruff and the full unit suite once on
the standalone `gh pr create` call. Verify benchmark scope and evidence
(steps 5–6) before the scope judge because the hook only warns if the
benchmark evaluator crashes. Confirm the hook ran and investigate any
warnings. Set `FF_PRE_PR_TIMINGS=1` in the hook environment to show elapsed
seconds per check and the slowest pytest durations.

For a standalone check, an unconfirmed hook or a different base, run the full
gate manually. Stop at the first failure, fix it and rerun. Never disable
the automatic hook or reuse a previous pass.

1. Run `bash scripts/docs-only.sh "$BASE..HEAD"`. Exit 1 means continue.
   Only exit 0 with a verified `[docs-only]` change can skip steps 2–6.
2. Run `ruff check --no-cache .`.
3. Run `ruff format --check --no-cache .`.
4. Run `pytest -m unit -q --durations=25`.
5. Scope the changed paths with `git diff --name-only --no-renames "$BASE...HEAD"` and pass
   the result to `python -m src.scripts.scope_positions --mode benchmark`.
   Check each listed position and at least one position for shared changes.
   If shared code affects a specific position, check that position.
6. Match `benchmark_history/*.json` entries' `code_fingerprints[POS]` to HEAD
   using `src/scripts/bench_fingerprint.py`. Produce local evidence with
   `python -m src.benchmarking.benchmark <POS ...> --no-sync`. Follow
   `.claude/hooks/pre-pr.sh` for AST-inert and low-risk additive exemptions
   and `src/scripts/pre_pr_bench_check.py` for legacy evidence, including
   the `outputs/models` timestamp fallback for a bare pipeline run.
7. Run `/prompts:pre-pr-judge` before `gh pr create` unless the change is trivial.

Report the exact commands run, pass/fail status, and any remaining gate friction.

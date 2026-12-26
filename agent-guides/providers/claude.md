# CLAUDE.md — Claude Code specifics

Start with [AGENTS.md](../../AGENTS.md), the shared router and core invariants. Read this reference only for the provider mechanisms relevant to the task. **This file adds only the Claude-Code-specific machinery**: hooks, skills, the scheduled audit routine, sub-agent/Workflow contracts, and auto-memory. The matching references are [Codex](codex.md) and [Gemini](gemini.md). Update shared behavior in `agent-workflows/` and maintain provider adapters where necessary; keep root provider files as short routers.

## Hooks (`.claude/settings.json` → `.claude/hooks/`)
- **`session-start.sh`** (SessionStart) — best-effort pull of Claude memory from S3 (always); then auto-links the parent checkout's gitignored `data/{raw,splits}` into the worktree (via `claude_link_worktree_data` in [.claude/hooks/lib.sh](../../.claude/hooks/lib.sh); idempotent, fail-open, no-op in the main checkout / remote single-clone) so data-dependent local runs can reuse the parent artifacts. Only remote/web sessions (`CLAUDE_CODE_REMOTE=true`) bootstrap Python 3.12 with seeded pip, install `requirements-dev.txt` through `uv pip --python <venv>/bin/python`, verify imports/tools, and write shell-quoted `VIRTUAL_ENV`/`PATH`/`PYTHONPATH` exports to `$CLAUDE_ENV_FILE` when supplied. A half-built venv is recreated; warm starts audit the existing environment. The hook timeout is 600 seconds. Local sessions stop after memory/data setup; use [SETUP.md](../../SETUP.md) for the venv.
- **`ruff-format.sh`** (PostToolUse: `Edit|Write|MultiEdit`) — `ruff format` the edited `.py` (silent, fail-open).
- **`guard-worktree-path.sh`** (PreToolUse: `Edit|Write|MultiEdit|NotebookEdit`)
  blocks (exit 2) a `file_path` under the parent root but outside
  `$CLAUDE_PROJECT_DIR`, reporting the corrected worktree path. Follow
  [worktree verification](../delivery.md#worktree-workflow) before editing;
  the hook is a backstop, not proof that an edit landed in the intended checkout.
- **`pre-pr.sh`** (PreToolUse: Bash `gh pr create`) — the deterministic gate: **B1** ruff check + ruff format --check + `pytest -m unit`; **B2** content-fingerprinted benchmark evidence, scoped by [`scope_positions.compute_benchmark_scope`](../../src/scripts/scope_positions.py) (ANY file under `src/{pos}/` scopes that position; `src/{shared,data,features}/**` + `src/config.py`/`src/__init__.py` = shared arm requiring evidence on ≥1 position; `src/batch/**` + `requirements.txt` exempt-but-reported). A position passes when some `benchmark_history/*.json` entry's `code_fingerprints[POS]` — recorded by all three benchmark writers (`benchmark.py` sequential, `parallel_train.py`, `src/batch/benchmark.py`) — matches the branch HEAD's fingerprint ([`src/scripts/bench_fingerprint.py`](../../src/scripts/bench_fingerprint.py)), so rebase/stash/checkout mtime churn can't invalidate real evidence and evidence recorded against different code can't pass. Fallback tiers: self-retiring legacy-mtime (active per position only until its first fingerprinted run) and permanent `{pos}/outputs/models` mtime (bare `run_pipeline` evidence, accepted with a nudge). **AST-inert** (comment/docstring/format-only) and additive-only-no-risky-token edits bypass B2; `[docs-only]` bypasses both. The B2 brain is unit-tested Python ([`src/scripts/pre_pr_bench_check.py`](../../src/scripts/pre_pr_bench_check.py); hook-level pins in [tests/hooks/test_pre_pr_b2.py](../../tests/hooks/test_pre_pr_b2.py)); an evaluator crash fails OPEN with a loud warning (never wedges the session). Scoped fix commands are printed on failure (~1–2 min/position warm) — don't force a full sweep; fix the gate / surface friction instead.
- **`post-pr-create.sh`** (PostToolUse: Bash after `gh pr create`) — injects the autonomous follow-up workflow below (it only injects the instruction; Claude executes it).
- **`post-pr-merge.sh`** runs after `gh pr merge` when GitHub confirms that the
  worktree's exact HEAD merged into `main`. The [shared hook library](../../scripts/agent-hooks-lib.sh)
  fast-forwards a clean parent on `main` with `pull --ff-only`. Separately,
  it copies changed, locally built split parquets only when `origin/main`
  still matches the verified merge and [scope_positions](../../src/scripts/scope_positions.py)
  identifies a training change. Copying is skipped if either checkout has a
  sealed release or a symlink at `data`, `data/splits` or any split parquet.
  Both steps are best effort.
- **`memory-sync-stop.sh`** (Stop) — best-effort `scripts/agent-memory-sync.sh all push`, pushing changed local Claude/Codex/Gemini memory trees to their separate S3 prefixes.

## The pre-PR / post-PR flow

Use [the shared delivery gates](../delivery.md#pr-and-merge-gates) for checks,
merge authorization, the silent-stop exception and final squash verification.
Before `gh pr create`, invoke Claude's
[pre-pr-judge wrapper](../../.claude/skills/pre-pr-judge/SKILL.md); the
[shared judge](../../agent-workflows/pre-pr-judge/instructions.md) owns its
rebase requirement, scope comparison and trivial-change exceptions.

After creation, [post-pr-create.sh](../../.claude/hooks/post-pr-create.sh) injects
Claude's follow-up: `/review`, localized fixes through Edit/Write, CI and
branch-specific merge handling. Architectural/design findings stop for user
judgment; `audit-*/tier-*` PRs require explicit owner merge sign-off under the
[solve-issues workflow](../../agent-workflows/solve-issues/instructions.md).
The hook supplies provider mechanics; it cannot override the shared delivery
gates or the user's current scope. Parent refresh/split promotion is handled
by the separate post-merge hook described above.

## Sub-agent contract — two shapes, picked by batch size
The [shared consolidation pattern](../delivery.md#when-making-changes) owns file-disjoint bundles and risk-tier PRs; this section covers Claude `Agent`/`Workflow` dispatch.
- **>10 items** (default for code-review remediation): spawn **as many file-disjoint worker sub-agents as possible**, but workers **DRAFT** commits in their isolated worktrees and do **NOT** push or open PRs. The orchestrator cherry-picks each risk-tier's worker commits onto a fresh staging branch from `origin/main` and opens **one PR per tier**. Spawn all tiers' workers at once; tiers order PR review, not dispatch, except in [solve-issues](../../agent-workflows/solve-issues/instructions.md#how-to-act-on-the-approved-plan), which runs one tier at a time. The [113-finding remediation record](../../todo/fixed-archive/fixed-code-review-remediation-110-of-113-findings-landed-across-3-file-disjo-b9c7951c.md) records the per-tier recipe.
- **<10 truly independent tasks:** the older per-worker-opens-PR shape is fine — each worker commits, pushes, and runs `gh pr create` itself.
- **Either shape:** workers MUST report ship-status (commit SHA, branch, files modified, findings skipped + why); the orchestrator verifies via `gh pr list` / `git log <worker-branch>` — incomplete worker output is a recurring failure mode the orchestrator catches.
- **Claude orchestration gotchas:** reported worker checks follow the [shared foreground rule](../delivery.md#when-making-changes): use `run_in_background: false` with a `timeout` up to 600000 ms, because a backgrounded run ends the turn before the check finishes and the transcript is reclaimed; `isolation: worktree` + `run_in_background: true` returns no `worktreePath:` — confirm via `git worktree list | grep agent-`; if a worker runs out of usage with a correct partial diff, take over its worktree directly rather than respawning; checklist finding→worker before spawning and reconcile fixed+leave==total before declaring done; in a `Workflow` script, inline large arrays as `const FILES = [...]` rather than passing them via `args` (`args.map` throws if the harness coerces args to a non-array).

## Scheduled routines
A Claude Code cloud routine (a claude.ai remote agent, on-demand — the recurring cron is disabled; fire it via `RemoteTrigger run`, see the routine README — or run the same audit locally in-session via the [`/audit` skill](../../.claude/skills/audit/SKILL.md), which reads the same shared instructions and files under the same labels) runs a **codebase audit**: it works through per-area scopes and standing cross-cutting lenses (parallel auditor workers at the agent's discretion), dedupes against open+closed `claude-audit` and `codex-audit` GitHub issues, and files **one issue per finding** labeled `claude-audit` + severity + model regress-risk + area, plus one closed `[claude-audit] checkpoint` issue per fire recording the audited SHA. Codex has a tracked wrapper that can file parallel history under `codex-audit`; both producers share the same master instructions. Those per-finding issues are consumed by the `solve-issues` wrappers ([`.claude/skills/solve-issues/SKILL.md`](../../.claude/skills/solve-issues/SKILL.md), [`.codex/prompts/solve-issues.md`](../../.codex/prompts/solve-issues.md)), which both read [`agent-workflows/solve-issues/instructions.md`](../../agent-workflows/solve-issues/instructions.md) to triage, severity-order, and bundle into tier-by-risk PRs. The actionable backlog is the open severity-labeled issues under either audit label; checkpoints carry no severity label.

The shared audit behavior is version-controlled in [`routines/audit/instructions.md`](../../routines/audit/instructions.md). Provider wrappers only set runtime/tool rules:
- [`routines/audit/instructions.md`](../../routines/audit/instructions.md) — shared mission, issue schema, dedupe, stop rules, verification, consolidation, and checkpoint behavior.
- [`shim.md`](../../.claude/routines/audit/shim.md) — the Claude dashboard shim; at run time it reads the shared instructions and applies Claude-only runtime rules.
- [`.claude/skills/audit/SKILL.md`](../../.claude/skills/audit/SKILL.md) — the local in-session skill twin of the shim (`/audit [tests|infrastructure]` covers the sibling routines too); audits `origin/main` (temp detached worktree when the session checkout isn't clean main).
- [`prompt.md`](../../.claude/routines/audit/prompt.md) — compatibility alias kept for any already-deployed dashboard shim that still reads the old path.
- [`config.json`](../../.claude/routines/audit/config.json) — deploy params (trigger id, model, cron, environment, allowed tools).
- [`README.md`](../../.claude/routines/audit/README.md) — the edit/push recipe and gotchas.

**To change what the audit does:** edit `routines/audit/instructions.md`, merge to `main` — the next fire picks it up through the wrapper, no dashboard push needed. **To change a deploy param or the Claude shim itself:** edit `config.json` / `shim.md`, then invoke `/schedule` and say "push the audit routine" (see the README). Keep `.claude/routines/audit/prompt.md` tracked as a wrapper unless you have confirmed the deployed dashboard shim no longer reads it.

**Two specialized sibling routines** extend the general audit with deeper, scoped passes that **reuse the same `claude-audit`/`codex-audit` labels, `agent-audit/v1` schema, and dedupe pool** — so they flow into the same `solve-issues` backlog and any overlap with the general audit is auto-suppressed. **tests-audit** ([`routines/tests-audit/instructions.md`](../../routines/tests-audit/instructions.md); Claude wrapper [`.claude/routines/tests-audit/`](../../.claude/routines/tests-audit), Codex [`.codex/automations/tests-audit/prompt.md`](../../.codex/automations/tests-audit/prompt.md), Gemini [`.agents/routines/tests-audit/prompt.md`](../../.agents/routines/tests-audit/prompt.md)) deep-audits the test suite (coverage gaps, fixture/`CONFIG_TINY` drift, test↔production parity, flakiness/isolation, markers, stale tests). **infrastructure-audit** ([`routines/infrastructure-audit/instructions.md`](../../routines/infrastructure-audit/instructions.md); same wrapper layout under `infrastructure-audit/`) deep-audits CI/CD, Batch/EC2 orchestration, Docker, serving/ECS deploy, IAM, and the artifact lifecycle. Each posts its own routine-distinct closed checkpoint (`[claude-audit] tests-audit checkpoint …` / `… infrastructure-audit checkpoint …`). Both are tracked-but-undeployed (empty `trigger_id`) — runnable locally today via `/audit tests` / `/audit infrastructure` (no deploy needed), or deploy via `/schedule` (see each routine's README); edit/push mechanics match the general audit.

## After a non-routine session, invoke the `post-session-critique` skill
Run when the user corrected your approach mid-flight, a non-obvious convention bit you, or something went unusually well because of a specific rule. The Claude skill is a wrapper over [`agent-workflows/post-session-critique/instructions.md`](../../agent-workflows/post-session-critique/instructions.md), which captures *prompt* lessons (proposed AGENTS.md, CLAUDE.md, or auto-memory edits) the way [todo/fixed-archive.md](../../todo/fixed-archive.md) captures *code* lessons. Skip if the session was routine.

## Auto-memory
Claude loads this project's machine-local auto-memory each session. Sync setup,
provider prefixes and overrides are documented in
[SETUP.md](../../SETUP.md#sync-agent-auto-memory-across-machines-owner-only);
[scripts/agent-memory-sync.sh](../../scripts/agent-memory-sync.sh) is the
implementation. Apply [the shared memory policy](../context-maintenance.md#memory)
to durable lessons and scoped retrieval pointers. A synced cache is not an
additional source of project truth.

Keep Claude harness troubleshooting in private Claude memory. Shared output
verification follows [the investigation guide](../investigation.md#verify-behavior-and-effective-state).
When browser verification needs predictions without model artifacts, inspect
the current [serving-cache builder contract](../../src/scripts/build_serving_cache.py); historical
preview-tool workarounds should not become unconditional browser instructions.

**The `MEMORY.md` index is generated, not hand-maintained.** It is a deterministic projection of the topic files, rebuilt from each file's frontmatter **`index_line`** by [scripts/memory_index.py](../../scripts/memory_index.py) in the SessionStart hook, and **excluded from the S3 sync** (the `claude` branch of [scripts/agent-memory-sync.sh](../../scripts/agent-memory-sync.sh) carries `--exclude "MEMORY.md"`). That is what makes the index **non-racy**: it is no longer shared mutable state, so concurrent / cross-platform sessions can't clobber each other's index lines. (Prior failure mode: a session overwriting the *synced* `MEMORY.md` wholesale dropped another session's just-added line, leaving the topic file present-but-unindexed — an orphan recall never surfaced.) **Convention when writing a memory:** set its **`index_line`** frontmatter (a `|-` block scalar holding the curated one-liner `[Title](slug.md) — hook`); a `MEMORY.md` line *without* a matching `index_line` is regenerated away next session (and flagged by the generator's description-fallback + the SessionStart orphan canary). Per Claude Code's load order (memory loads **before** SessionStart hooks), a regeneration lands the **next** session — the index stays complete + orphan-free, with cross-session new memories appearing within one cycle. The generator is stdlib-only (the hook runs before any venv) and **trims hooks to fit the ~24.4 KB auto-load cap**: when the full index would exceed it, hooks are shortened under the largest uniform per-line byte cap that fits (`[title](slug.md)` links are never cut; the loader's own truncation would instead silently drop the alphabetical tail — `project_*`/`user_*`) and a WARN names how many curated lines were trimmed. If fixed link prefixes and hookless lines alone exceed the cap, it preserves them and emits an explicit over-cap warning. Either warning means prune/consolidate topic files (`consolidate-memory` skill), not raise the cap.

# GEMINI.md — Gemini CLI / Antigravity specifics

Use [AGENTS.md](../../AGENTS.md) for shared rules and [GEMINI.md](../../GEMINI.md)
for the provider entrypoint. The local Antigravity CLI (`agy`) and the
GitHub Actions integration have different tools and environments. Check
which runtime is active before relying on a hook or skill.

## Agent Skills (`.agents/skills/`)

Use the Gemini runtime block in the [shared wrappers](../../.agents/skills/).
When available, invoke a skill with `activate_skill(name="solve-issues")` or the
corresponding name below. Edit shared behavior in [agent-workflows/](../../agent-workflows/).

- [solve-issues](../../agent-workflows/solve-issues/instructions.md) triages
  both `claude-audit` and `codex-audit` findings. Group fixes by risk and
  file ownership. Obtain explicit owner sign-off before merging.
- [pre-pr-judge](../../agent-workflows/pre-pr-judge/instructions.md) compares
  the diff with the original request before opening a PR. Delegate the
  scope read when supported.
- [post-session-critique](../../agent-workflows/post-session-critique/instructions.md)
  captures non-routine lessons under the [context policy](../context-maintenance.md).
  The repo's Claude-only `worktree-cleanup` has no shared Gemini wrapper.

## Auto-Memory & State

The [sync script](../../scripts/agent-memory-sync.sh) derives the project name
from the main checkout's basename, lowercasing and replacing spaces and
underscores with hyphens. Check `scripts/agent-memory-sync.sh gemini path`.
Set `GEMINI_MEMORY_DIR` if the derived
`${GEMINI_HOME:-~/.gemini}/tmp/<project>/memory` differs from the runtime.
The global `~/.gemini/GEMINI.md` lies outside the default sync tree.

With `FF_MEMORY_S3_BUCKET` set, session start attempts a Gemini pull and
session end attempts an all-provider push.
Check [sync settings](../../SETUP.md#sync-agent-auto-memory-across-machines-owner-only)
and the active provider's memory rules first. Keep personal notes private
and put durable project rules in the relevant [guide](../README.md) or ADR.

## Hooks (`.gemini/hooks/` + `.gemini/settings.json`)

[Local settings](../../.gemini/settings.json) register commands under
`$GEMINI_PROJECT_DIR/.gemini/hooks/`. The [adapter](../../.gemini/hooks/lib.sh)
reads both `TargetFile` and `file_path`. Check the configured matchers when
adding a new tool name.

- Before edits, the [worktree guard](../../.gemini/hooks/guard-worktree-path.sh)
  blocks parent-checkout paths with exit code 2. If jq is unavailable, it
  tries Python 3. With neither installed it warns and cannot check the path.
- Before `run_command` or `run_shell_command`, the [pre-PR wrapper](../../.gemini/hooks/pre-pr.sh)
  delegates a top-level `gh pr create` to the [shared gate](../../.claude/hooks/pre-pr.sh).
  The wrapper requires jq. If the hook cannot run, perform the checks manually,
  including [benchmark evidence](../environment.md#benchmark-evidence).
- After edits, the [formatter](../../.gemini/hooks/ruff-format.sh) looks for
  Ruff in the worktree and main checkout environments.

See [hook tests](../../tests/scripts/test_gemini_hooks.py) and
[provider parity tests](../../tests/scripts/test_cross_model_parity.py).
CI starts from a clean checkout. Verify its own checks independently.

## CI Workflows (`.github/workflows/gemini-*.yml`)
The [`run-gemini-cli`](https://github.com/google-github-actions/run-gemini-cli) GitHub-App integration lives in `.github/workflows/gemini-*.yml`, with command definitions in `.github/commands/gemini-*.toml` and model config in `.gemini/settings.json`. `gemini-dispatch.yml` routes events to the reusable `gemini-{review,triage,invoke,plan-execute}.yml` workflows (`@gemini-cli` comments from OWNER/MEMBER/COLLABORATOR, auto-review on PR open, auto-triage on issue open); `gemini-scheduled-triage.yml` runs an hourly issue-triage cron.

**Gated OFF by default.** The two entry points (`gemini-dispatch.yml`, `gemini-scheduled-triage.yml`) only run when the repo **variable** `GEMINI_ENABLED == 'true'`, so merging the workflows never auto-runs-and-fails (or spams error comments) before the backend is configured. To enable:
1. Stand up the Google backend — a Gemini API key, **or** Vertex AI via Workload Identity Federation — and install the gemini-cli GitHub App.
2. Configure repo **secrets** (`APP_PRIVATE_KEY`, `GEMINI_API_KEY` and/or `GOOGLE_API_KEY`) and **variables** (`APP_ID`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `SERVICE_ACCOUNT_EMAIL`, `GCP_WIF_PROVIDER`, `GEMINI_MODEL`, `GEMINI_CLI_VERSION`, `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_GENAI_USE_GCA`, `UPLOAD_ARTIFACTS`) — see each workflow's `with:` block for the authoritative set.
3. Set the repo variable `GEMINI_ENABLED=true`.

## Audit Routine Wrappers (`.agents/routines/`)
Gemini wrappers for the shared audit routines live under `.agents/routines/<name>/prompt.md`. They set `AUDIT_PROVIDER=Gemini` and — because Gemini has no provider-specific audit label — file under the shared `claude-audit` label, deduping against both providers' pools (the project decision is to reuse the existing `claude-audit`/`codex-audit` labels and the `agent-audit/v1` schema, not mint new ones). Tracked today:
- **audit** (general code audit): [`.agents/routines/audit/prompt.md`](../../.agents/routines/audit/prompt.md) → shared [`routines/audit/instructions.md`](../../routines/audit/instructions.md) (the general per-area + cross-cutting codebase audit; findings feed the `solve-issues` backlog).
- **tests-audit**: [`.agents/routines/tests-audit/prompt.md`](../../.agents/routines/tests-audit/prompt.md) → shared [`routines/tests-audit/instructions.md`](../../routines/tests-audit/instructions.md) (deep-audits the test suite).
- **infrastructure-audit**: [`.agents/routines/infrastructure-audit/prompt.md`](../../.agents/routines/infrastructure-audit/prompt.md) → shared [`routines/infrastructure-audit/instructions.md`](../../routines/infrastructure-audit/instructions.md) (deep-audits CI/CD, Batch/EC2, Docker, serving/ECS, IAM, artifact lifecycle).

These are tracked prompt templates; a Gemini run is pointed at one to execute it (no active automation is created here).

#!/bin/bash
# PostToolUse hook: after `gh pr merge`, fast-forward the main/parent checkout's
# `main` branch to origin/main so it tracks the squash-merge that just landed.
# The parent never self-updates — worktrees branch from origin/main and
# `gh pr merge` lands on the remote, so the parent's local `main` drifts stale.
#
# GUARDED in agent_hooks_refresh_parent_main: skips when the parent holds a non-main
# branch or has uncommitted WIP (it can be another agent's `codex/*` checkout),
# and uses `pull --ff-only` so it can never create a merge commit or clobber
# work. Best-effort: a failed/skipped refresh never blocks anything.
set -eu

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=.claude/hooks/lib.sh
. "$script_dir/lib.sh"

jq_bin="$(agent_hooks_find_jq)" || exit 0
input="$(cat)"
cmd=$(printf '%s' "$input" | "$jq_bin" -r '.tool_input.command // empty')
case "$cmd" in *gh*) ;; *) exit 0 ;; esac
agent_hooks_command_invokes_gh_pr_subcommand merge "$cmd" || exit 0

# Run from a path inside the repo so `git worktree list` resolves the parent.
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || true

# Claude's successful Bash result normally carries stdout/stderr, without an
# exit-code field. Reject explicit failures, then verify the remote PR itself.
# shellcheck disable=SC2016
printf '%s' "$input" | "$jq_bin" -e '
  (.tool_response // {}) as $r |
  if ($r | type) == "object" then
    (($r.exit_code // $r.exitCode // 0) == 0 and $r.interrupted != true and $r.is_error != true)
  else true end' >/dev/null || exit 0
root="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
agent_hooks_post_merge "$root" "$jq_bin"

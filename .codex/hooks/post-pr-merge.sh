#!/usr/bin/env bash
# PostToolUse hook: after `gh pr merge`, fast-forward the main/parent checkout's
# `main` to origin/main (the squash-merge just landed). Parity twin of
# .claude/hooks/post-pr-merge.sh. GUARDED in agent_hooks_refresh_parent_main: skips a
# non-main / dirty parent and uses `pull --ff-only`, so it never clobbers work.
set -u

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=.codex/hooks/lib.sh
. "$script_dir/lib.sh"

jq_bin="$(agent_hooks_find_jq)" || exit 0
input="$(cat)"
cmd=$(printf '%s' "$input" | "$jq_bin" -r '.tool_input.CommandLine // .tool_input.command // empty')
case "$cmd" in *gh*) ;; *) exit 0 ;; esac
agent_hooks_command_invokes_gh_pr_subcommand merge "$cmd" || exit 0
codex_hook_can_verify_pr "$input" || exit 0

root="$(codex_project_root "$input" "$jq_bin")"
agent_hooks_post_merge "$root" "$jq_bin"

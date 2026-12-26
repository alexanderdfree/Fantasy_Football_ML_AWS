#!/usr/bin/env bash
_codex_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/agent-hooks-lib.sh
. "$_codex_lib_dir/../../scripts/agent-hooks-lib.sh"

codex_project_root() {
  local candidate
  candidate=$(printf '%s' "$1" | "$2" -r '.cwd // empty' 2>/dev/null || true)
  candidate="${candidate:-${CODEX_PROJECT_DIR:-${CLAUDE_PROJECT_DIR:-$PWD}}}"
  git -C "$candidate" rev-parse --show-toplevel 2>/dev/null || printf '%s\n' "$candidate"
}

# Codex 0.153.4 unified exec sends raw stdout here, without an exit status.
# A string (including empty stdout) therefore requires a separate PR-state
# lookup. Reject explicit structured failures/pending responses when provided;
# never interpret exit-code-looking text printed by the command as status.
codex_hook_can_verify_pr() {
  local codex_python_bin
  codex_python_bin="$(agent_hooks_find_python)" || return 1
  printf '%s' "$1" | "$codex_python_bin" -c 'import json, sys
try:
    response = json.load(sys.stdin).get("tool_response")
    code = response.get("exit_code", response.get("exitCode")) if isinstance(response, dict) else None
    sys.exit(0 if isinstance(response, str) or (type(code) is int and code == 0) else 1)
except (ValueError, TypeError, AttributeError):
    sys.exit(1)'
}

codex_worktrees_dir() {
  printf '%s/worktrees\n' "${CODEX_HOME:-$HOME/.codex}"
}

codex_is_clean_codex_worktree() {
  local root="$1"
  local main_worktree="${2:-}"
  local worktrees_dir repo_name

  [ -n "$main_worktree" ] || return 1
  [ "$root" != "$main_worktree" ] || return 1

  worktrees_dir="$(codex_worktrees_dir)"
  repo_name="$(basename "$main_worktree")"
  case "$root" in
    "$worktrees_dir"/*/"$repo_name") ;;
    *) return 1 ;;
  esac

  [ -z "$(git -C "$root" status --porcelain 2>/dev/null)" ]
}

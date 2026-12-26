#!/usr/bin/env bash
# Helpers for the Codex (.codex/) hooks.
#
# The provider-neutral core (gh-pr tokenizer, find_jq, main_worktree,
# tool_command) lives once in scripts/agent-hooks-lib.sh (audit P4); this file
# sources it and re-exports those under the codex_* names the hooks/tests call,
# then defines the genuinely Codex-specific bits (apply_patch path parsing,
# CODEX_HOME worktree classification).

_codex_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/agent-hooks-lib.sh
. "$_codex_lib_dir/../../scripts/agent-hooks-lib.sh"

codex_python_bin="$(agent_hooks_find_python || true)"

# Re-export the shared core under the codex_* prefix. codex_hook_command is the
# Codex name for the shared tool_command extractor.
codex_find_jq() { agent_hooks_find_jq "$@"; }
codex_main_worktree() { agent_hooks_main_worktree "$@"; }
# Resolve symlinks and dot segments before comparing paths. Missing leaf files
# are valid for Add File. The caller supplies the event cwd for relative paths.
codex_abs_path() {
  [ -n "$codex_python_bin" ] || return 1
  agent_hooks_abs_path "$1" "$2" "$codex_python_bin"
}
codex_hook_command() {
  if [ -n "$2" ]; then
    agent_hooks_tool_command "$@"
  elif [ -n "$codex_python_bin" ]; then
    printf '%s' "$1" | "$codex_python_bin" -c 'import json, sys
sys.stdout.reconfigure(newline="\n")
try:
    value = json.load(sys.stdin).get("tool_input") or {}
    print(value.get("CommandLine") or value.get("command") or "")
except (ValueError, TypeError, AttributeError):
    sys.exit(0)'
  fi
}
codex_command_invokes_gh_pr_create() { agent_hooks_command_invokes_gh_pr_create "$@"; }
codex_command_invokes_gh_pr_merge() { agent_hooks_command_invokes_gh_pr_merge "$@"; }

# --- Codex-specific helpers ---------------------------------------------------

codex_project_cwd() {
  local input="$1"
  local jq_bin="$2"
  local candidate=""

  if [ -n "$jq_bin" ]; then
    candidate=$(printf '%s' "$input" | "$jq_bin" -r '.cwd // empty' 2>/dev/null || true)
  elif [ -n "$codex_python_bin" ]; then
    candidate=$(printf '%s' "$input" | "$codex_python_bin" -c 'import json, sys
sys.stdout.reconfigure(newline="\n")
try:
    print(json.load(sys.stdin).get("cwd") or "")
except Exception:
    sys.exit(0)' 2>/dev/null || true)
  fi
  if [ -z "$candidate" ]; then
    candidate="${CODEX_PROJECT_DIR:-${CLAUDE_PROJECT_DIR:-$PWD}}"
  fi
  printf '%s\n' "$candidate"
}

codex_project_root() {
  local candidate
  candidate="$(codex_project_cwd "$1" "$2")"
  git -C "$candidate" rev-parse --show-toplevel 2>/dev/null || printf '%s\n' "$candidate"
}

# Codex 0.153.4 unified exec sends raw stdout here, without an exit status.
# A string (including empty stdout) therefore requires a separate PR-state
# lookup. Reject explicit structured failures/pending responses when provided;
# never interpret exit-code-looking text printed by the command as status.
codex_hook_can_verify_pr() {
  [ -n "$codex_python_bin" ] || return 1
  printf '%s' "$1" | "$codex_python_bin" -c 'import json, sys
try:
    response = json.load(sys.stdin).get("tool_response")
    code = response.get("exit_code", response.get("exitCode")) if isinstance(response, dict) else None
    sys.exit(0 if isinstance(response, str) or (type(code) is int and code == 0) else 1)
except (ValueError, TypeError, AttributeError):
    sys.exit(1)'
}

codex_current_pr() {
  agent_hooks_current_pr "$@"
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

codex_patch_paths() {
  sed -n \
    -e 's/^\*\*\* Add File: //p' \
    -e 's/^\*\*\* Update File: //p' \
    -e 's/^\*\*\* Delete File: //p' \
    -e 's/^\*\*\* Move to: //p'
}

codex_tool_paths() {
  local input="$1"
  local jq_bin="$2"
  local direct=""
  if [ -n "$jq_bin" ]; then
    direct=$(printf '%s' "$input" | "$jq_bin" -r '.tool_input.file_path // .tool_input.notebook_path // empty' 2>/dev/null || true)
  elif [ -n "$codex_python_bin" ]; then
    direct=$(printf '%s' "$input" | "$codex_python_bin" -c 'import json, sys
sys.stdout.reconfigure(newline="\n")
try:
    ti = json.load(sys.stdin).get("tool_input") or {}
except Exception:
    sys.exit(0)
print(ti.get("file_path") or ti.get("notebook_path") or "")' 2>/dev/null || true)
  fi
  if [ -n "$direct" ]; then
    printf '%s\n' "$direct"
  fi
  codex_hook_command "$input" "$jq_bin" | codex_patch_paths
}

codex_json_context() {
  local event="$1"
  local context="$2"
  local jq_bin="${3:-}"
  if [ -z "$jq_bin" ]; then
    jq_bin="$(agent_hooks_find_jq)" || return 0
  fi
  "$jq_bin" -n --arg event "$event" --arg context "$context" '{
    hookSpecificOutput: {
      hookEventName: $event,
      additionalContext: $context
    }
  }'
}

#!/usr/bin/env bash
_gemini_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/agent-hooks-lib.sh
. "$_gemini_lib_dir/../../scripts/agent-hooks-lib.sh"

# Project root: prefer the runtime-provided absolute path (Antigravity exports
# GEMINI_PROJECT_DIR and a CLAUDE_PROJECT_DIR compat alias), else the stdin `cwd`,
# else $PWD; then resolve to the git toplevel.
gemini_project_root() {
  local input="$1"
  local jq_bin="$2"
  local candidate="${GEMINI_PROJECT_DIR:-${CLAUDE_PROJECT_DIR:-}}"

  if [ -z "$candidate" ] && [ -n "$jq_bin" ]; then
    candidate=$(printf '%s' "$input" | "$jq_bin" -r '.cwd // empty' 2>/dev/null || true)
  elif [ -z "$candidate" ] && command -v python3 >/dev/null 2>&1; then
    candidate=$(printf '%s' "$input" | python3 -c 'import json, sys
try:
    print(json.load(sys.stdin).get("cwd") or "")
except Exception:
    sys.exit(0)' 2>/dev/null || true)
  fi
  if [ -z "$candidate" ]; then
    candidate="$PWD"
  fi

  git -C "$candidate" rev-parse --show-toplevel 2>/dev/null || printf '%s\n' "$candidate"
}

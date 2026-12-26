#!/usr/bin/env bash
# AfterTool hook (matcher: write_file|replace): run ruff format on Python files
# Gemini/Antigravity just wrote. Parity twin of .claude/hooks/ruff-format.sh and
# the Codex one. Non-blocking (AfterTool) and fail-open.
set -u

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=.gemini/hooks/lib.sh
. "$script_dir/lib.sh"

jq_bin="$(gemini_find_jq || true)"
input="$(cat)"
root="$(gemini_project_root "$input" "$jq_bin")"
# Gemini emits one path. Keep any embedded newlines in that single argument.
IFS= read -r -d '' file < <(gemini_tool_paths "$input" "$jq_bin") || true
agent_hooks_format_python "$root" "$root" "${file%$'\n'}"

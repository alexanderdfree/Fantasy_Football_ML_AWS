#!/bin/bash
# PostToolUse hook: auto-format Python files after Edit/Write.
# Reads the Claude Code tool-call JSON from stdin and runs `ruff format` on the
# edited file if it is a .py file inside this project. Silent on success.
set -eu

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$script_dir/lib.sh"

jq_bin="$(claude_find_jq)" || exit 0
# Claude supplies one filename, which can itself contain a newline.
IFS= read -r -d '' file < <("$jq_bin" -j '(.tool_input.file_path // empty), "\u0000"') || exit 0
[ -n "$file" ] || exit 0
agent_hooks_format_python "$CLAUDE_PROJECT_DIR" "$CLAUDE_PROJECT_DIR" "$file"

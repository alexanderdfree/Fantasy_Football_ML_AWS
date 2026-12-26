#!/usr/bin/env bash
# PostToolUse hook: run ruff format on Python files touched by Codex apply_patch.
set -u

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=.codex/hooks/lib.sh
. "$script_dir/lib.sh"

jq_bin="$(codex_find_jq)" || exit 0
input="$(cat)"
cwd="$(codex_project_cwd "$input" "$jq_bin")"
root="$(codex_project_root "$input" "$jq_bin")"
# Only patch headers carry a list of paths. Preserve embedded newlines in
# direct Edit/Write paths and remove only the extractor's final newline.
IFS= read -r -d '' file < <(codex_direct_path "$input" "$jq_bin") || true
if [ -n "$file" ]; then
  agent_hooks_format_python "$root" "$cwd" "${file%$'\n'}"
else
  agent_hooks_format_python "$root" "$cwd" < <(codex_hook_command "$input" "$jq_bin" | codex_patch_paths)
fi

#!/usr/bin/env bash
set -u

# shellcheck source=.gemini/hooks/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

jq_bin="$(agent_hooks_find_jq)" || exit 0
input="$(cat)"
root="$(gemini_project_root "$input" "$jq_bin")"
export GEMINI_PRE_PR_WRAPPER=1
agent_hooks_pre_pr "$root" "$input" "$jq_bin"

#!/usr/bin/env bash
set -u

# shellcheck source=.codex/hooks/lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

agent_hooks_edit codex format

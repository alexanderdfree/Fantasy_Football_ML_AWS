#!/usr/bin/env bash
# Only subjects and squash constituent bullets can opt out. A mention
# elsewhere in a commit body (e.g. documenting this rule) must not skip CI.
# Callers choose the git range. A missing range never grants an exemption.
set -uo pipefail
commits=$(git rev-list "$@") || exit 2
for sha in $commits; do
  if git log -1 --format=%B "$sha" | awk '
    (NR == 1 || /^\* /) && index($0, "[docs-only]") { found = 1 }
    END { exit !found }
  '; then
    exit 0
  fi
done
exit 1

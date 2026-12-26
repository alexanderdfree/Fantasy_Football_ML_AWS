#!/usr/bin/env bash
# Append this training run before rollout, and before Batch marks success.
# HEAD_SHA is the selected image source, which may differ from GITHUB_SHA.
set -euo pipefail
: "${HEAD_SHA:?missing training source}" "${BRANCH:?missing history branch}"
read -ra positions <<< "${POSITIONS:?missing training positions}"

case "$1" in
  batch)
    # The completing jobs already published the immutable row (including
    # hardware labels and note). Fetch that run, never the latest metrics.
    label=Batch
    args=(--run-id "${FF_BENCHMARK_RUN_ID:?missing Batch run}")
    ;;
  ec2)
    label=EC2
    args=(--instance-type "g6.xlarge (On-Demand)" --note "EC2 auto-run (${HEAD_SHA::7})")
    pr=$(gh api "/repos/$GITHUB_REPOSITORY/commits/$HEAD_SHA/pulls" \
      --jq '.[0].number // empty' 2>/dev/null || true)
    if [ -n "$pr" ]; then
      args+=(--pr-number "$pr")
    fi
    ;;
  *) echo "Expected batch or ec2" >&2; exit 1 ;;
esac

git pull --rebase origin "$BRANCH"
python -m src.batch.benchmark --download-only --backend "$1" \
  --positions "${positions[@]}" --git-hash "$HEAD_SHA" "${args[@]}"
git restore --worktree benchmark_results.json

git add benchmark_history/
if git diff --cached --quiet -- benchmark_history/; then
  echo "No history changes"
  exit 0
fi
if ! git diff --cached --quiet -- . ':(exclude)benchmark_history/'; then
  echo "Refusing to commit changes outside benchmark_history/" >&2
  git diff --cached --name-only >&2
  exit 1
fi
git config user.name "github-actions[bot]"
git config user.email "github-actions[bot]@users.noreply.github.com"
git commit -m "chore(ci): append $label benchmark run ${HEAD_SHA::7}"
for attempt in 1 2 3; do
  if git push origin HEAD:"refs/heads/$BRANCH"; then
    exit 0
  fi
  if [ "$attempt" -lt 3 ]; then
    git pull --rebase origin "$BRANCH"
  fi
done
echo "Push failed after 3 attempts" >&2
exit 1

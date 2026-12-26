#!/usr/bin/env bash
# Helpers for the Claude Code (.claude/) hooks.
#
# The provider-neutral core (gh-pr tokenizer, find_jq, main_worktree) lives once
# in scripts/agent-hooks-lib.sh (audit P4); this file sources it and re-exports
# those under the claude_* names the hooks/tests call (the tokenizer is pinned by
# tests/hooks/test_pr_tokenizer.py), then defines the genuinely Claude-specific
# bits (worktree data-link, the memory orphan-index check).

_claude_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/agent-hooks-lib.sh
. "$_claude_lib_dir/../../scripts/agent-hooks-lib.sh"

# Re-export the shared core under the claude_* prefix.
claude_find_jq() { agent_hooks_find_jq "$@"; }
claude_command_invokes_gh_pr_subcommand() { agent_hooks_command_invokes_gh_pr_subcommand "$@"; }
claude_command_invokes_gh_pr_create() { agent_hooks_command_invokes_gh_pr_create "$@"; }
claude_command_invokes_gh_pr_merge() { agent_hooks_command_invokes_gh_pr_merge "$@"; }

# --- Claude-specific helpers --------------------------------------------------

# Link the parent checkout's gitignored data/{raw,splits} into a worktree so the
# pre-PR `pytest -m unit` (reads data/{raw,splits}/*.parquet) works without a slow
# first pull. Mirrors scripts/codex-fresh-worktree.sh's linker. Idempotent +
# fail-open; no-op in the main checkout, when the parent has no prebuilt data, or
# when the worktree already has its own real data dir (a locally-built splits).
# $1 = worktree root (defaults to CWD).
claude_link_worktree_data() {
  local wt parent src dst d linked=""
  wt="$(git -C "${1:-.}" rev-parse --show-toplevel 2>/dev/null || true)"
  [ -n "$wt" ] || return 0
  parent="$(agent_hooks_main_worktree "$wt")"
  { [ -n "$parent" ] && [ -d "$parent" ] && [ "$wt" != "$parent" ]; } || return 0
  for d in raw splits; do
    src="$parent/data/$d"
    dst="$wt/data/$d"
    [ -e "$src" ] || continue        # parent has nothing to link
    [ -e "$dst" ] && continue        # already present (real dir OR resolving symlink)
    [ -L "$dst" ] && rm -f "$dst"     # dangling symlink from a prior parent state
    mkdir -p "$wt/data"
    ln -s "$src" "$dst" 2>/dev/null && linked="$linked $d" || true
  done
  [ -n "$linked" ] && echo "worktree data: linked$linked from $parent"
  return 0
}

# List memory files present in the Claude memory dir ($1) but NOT referenced in
# its MEMORY.md index — the "orphan" signature of an index edit lost to the
# last-writer-wins S3 sync. MEMORY.md is rewritten wholesale by every session
# that records a memory, so two overlapping (often cross-platform) sessions each
# overwrite it from the same base: the later push wins and the earlier session's
# index line vanishes. The topic file itself survives (push is additive, no
# --delete), leaving it present-but-unindexed → recall never surfaces it.
#
# Pure + READ-ONLY: prints one basename per orphan to stdout, nothing when the
# index is complete or absent. session-start.sh only WARNS on the output; it
# deliberately does not auto-edit MEMORY.md, which would add yet another
# concurrent writer to the very file that is the collision point. $1 = memory dir.
claude_list_unindexed_memories() {
  local memdir="${1:-}" index f base
  [ -n "$memdir" ] && [ -f "$memdir/MEMORY.md" ] || return 0
  index="$memdir/MEMORY.md"
  for f in "$memdir"/*.md; do
    [ -e "$f" ] || continue
    base="$(basename "$f")"
    [ "$base" = "MEMORY.md" ] && continue
    # Match the exact markdown link target "](<base>)" (fixed-string) so a slug
    # that is a substring of another (foo.md vs foobar.md) is not a false match.
    grep -qF "]($base)" "$index" || printf '%s\n' "$base"
  done
}

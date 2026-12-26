#!/usr/bin/env bash
# Shared worktree setup, PR command matching, and merge housekeeping.
# The edit handler owns path parsing, containment and formatting.

# Resolve jq: prefer PATH, fall back to common absolute install locations so the
# hooks work whether or not jq lives at /usr/bin (WSL/dev boxes differ from CI).
agent_hooks_find_jq() {
  local candidate
  for candidate in jq /usr/bin/jq /usr/local/bin/jq /opt/homebrew/bin/jq /home/linuxbrew/.linuxbrew/bin/jq; do
    if command -v "$candidate" >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

# The main/parent checkout = the FIRST entry of `git worktree list` (git always
# lists the primary working tree first). $1 = a dir inside the repo (default CWD),
# unifying the Claude no-arg form and the Codex root-arg form.
agent_hooks_main_worktree() {
  local root="${1:-.}"
  local out first
  # Capture git output fully (command substitution) before slicing it. The old
  # `git ... | awk '...exit'` pipeline made awk close git's stdout after line 1,
  # so git took SIGPIPE and returned 141; under the launcher's `set -euo pipefail`
  # that aborted codex-fresh-worktree.sh before a worktree was created (#1369).
  out="$(git -C "$root" worktree list --porcelain 2>/dev/null)" || return 0
  first="${out%%$'\n'*}"  # primary worktree is git's first --porcelain entry
  first="${first%$'\r'}"  # strip trailing CR (Windows git)
  case "$first" in
    "worktree "*) printf '%s\n' "${first#worktree }" ;;
  esac
}

# Select a Python 3 interpreter for path resolution and JSON fallbacks.
agent_hooks_find_python() {
  local candidate
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 \
      && "$candidate" -c 'import sys; sys.exit(sys.version_info[0] != 3)' >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

# Python is needed to resolve filesystem aliases. Never allow an edit if the
# guard itself fails. Formatting after a successful edit is best effort.
agent_hooks_edit() {
  local py
  if ! py="$(agent_hooks_find_python)"; then
    [ "$2" = guard ] || return 0
    echo "guard-worktree-path: Python 3 is required to validate resolved paths" >&2
    return 2
  fi
  if [ "$2" = guard ]; then
    "$py" "$(dirname "${BASH_SOURCE[0]}")/agent_edit.py" "$@" || return 2
  else
    "$py" "$(dirname "${BASH_SOURCE[0]}")/agent_edit.py" "$@" 2>/dev/null || true
  fi
  return 0
}

# Called by SessionStart and the fresh-worktree launcher. Keep local datasets.
agent_hooks_link_worktree_data() {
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

# Sealed raw inputs and splits are one release; copying only the parquets would
# leave their provenance marker/checksums describing different bytes.
agent_hooks_data_is_sealed() {
  local root
  for root in "$@"; do
    if [ -f "$root/data/raw/.release.json" ] || [ -f "$root/data/splits/release-inputs.json" ]; then
      return 0
    fi
  done
  return 1
}

agent_hooks_current_pr() {
  local root="$1" jq_bin="$2" branch head metadata
  branch="$(git -C "$root" symbolic-ref --quiet --short HEAD)" || return 1
  head="$(git -C "$root" rev-parse HEAD)" || return 1
  metadata="$(cd "$root" && gh pr view "$branch" --json state,baseRefName,headRefOid,mergeCommit 2>/dev/null)" || return 1
  # shellcheck disable=SC2016
  printf '%s' "$metadata" | "$jq_bin" -e --arg head "$head" 'select(.headRefOid == $head)'
}

agent_hooks_merged_pr_commit() {
  local metadata jq_bin="$2"
  metadata="$(agent_hooks_current_pr "$1" "$jq_bin")" || return 1
  printf '%s' "$metadata" | "$jq_bin" -er '
    select(.state == "MERGED" and .baseRefName == "main")
    | .mergeCommit.oid | strings | select(test("^[0-9a-f]{40}$"))'
}

# Best-effort fast-forward of the main/parent checkout's `main` branch to
# origin/main. GUARDED so it never clobbers another agent's work: the parent can
# hold a `codex/*` branch with uncommitted WIP (AGENTS.md "Worktree workflow").
# Skips unless the parent is on `main` with a clean tree; uses `pull --ff-only`
# so it can never create a merge commit. Echoes ONE status line; always succeeds.
agent_hooks_refresh_parent_main() {
  local root="$1"
  local main_wt branch worktree_status short
  main_wt="$(agent_hooks_main_worktree "$root")"
  if [ -z "$main_wt" ] || [ ! -d "$main_wt" ]; then
    echo "parent refresh skipped: main checkout not found"
    return 0
  fi
  branch="$(git -C "$main_wt" branch --show-current 2>/dev/null || true)"
  if [ "$branch" != "main" ]; then
    echo "parent refresh skipped: $main_wt on '$branch' (not main)"
    return 0
  fi
  worktree_status="$(git -C "$main_wt" status --porcelain 2>/dev/null)" || {
    echo "parent refresh skipped: could not verify clean checkout"
    return 0
  }
  if [ -n "$worktree_status" ]; then
    echo "parent refresh skipped: $main_wt has uncommitted changes"
    return 0
  fi
  if git -C "$main_wt" pull --ff-only --quiet origin main >/dev/null 2>&1; then
    short="$(git -C "$main_wt" rev-parse --short HEAD 2>/dev/null || true)"
    echo "parent refresh: $main_wt fast-forwarded to origin/main ($short)"
  else
    echo "parent refresh skipped: ff-only pull failed (diverged or offline)"
  fi
  return 0
}

# A verified PR merge can promote loose splits only while origin/main is
# still at that merge. These ignored files are independent of the parent's
# branch. Leave sealed snapshots and symlinked splits alone.
agent_hooks_promote_worktree_splits() {
  local wt="$1"
  local merged_commit="$2"
  local parent wt_splits parent_splits f py changed positions copied=0
  [ -n "$merged_commit" ] || return 0
  [ -n "$wt" ] || {
    echo "splits promote: no worktree root" >&2
    return 0
  }
  parent="$(agent_hooks_main_worktree "$wt")"
  { [ -n "$parent" ] && [ -d "$parent" ]; } || {
    echo "splits promote: main checkout not found" >&2
    return 0
  }
  [ "$wt" != "$parent" ] || {
    echo "splits promote: running in the main checkout, nothing to promote" >&2
    return 0
  }
  wt_splits="$wt/data/splits"
  parent_splits="$parent/data/splits"
  if agent_hooks_data_is_sealed "$wt" "$parent"; then
    echo "splits promote: sealed data snapshot detected; refresh raw and splits together using a coherent release download or rebuild" >&2
    return 0
  fi
  # Check both ends of every copy before writing the first split. A link
  # in the parent can otherwise redirect cp into an unrelated dataset.
  for f in data data/splits data/splits/{train,val,test}.parquet; do
    if [ -L "$wt/$f" ] || [ -L "$parent/$f" ]; then
      echo "splits promote: symlink at $f in worktree or parent; skipping all splits" >&2
      return 0
    fi
  done
  if [ ! -d "$wt_splits" ]; then
    echo "splits promote: worktree has no local data/splits (shares the parent's)" >&2
    return 0
  fi
  for f in train val test; do
    [ -f "$wt_splits/$f.parquet" ] || {
      echo "splits promote: worktree data/splits missing $f.parquet" >&2
      return 0
    }
  done
  py="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
  [ -n "$py" ] || {
    echo "splits promote: python3 not found; cannot check scope_positions" >&2
    return 0
  }
  if ! git -C "$wt" fetch origin main --quiet 2>/dev/null; then
    echo "splits promote: could not refresh main; skipping worktree splits" >&2
    return 0
  fi
  if [ "$(git -C "$wt" rev-parse origin/main 2>/dev/null)" != "$merged_commit" ]; then
    echo "splits promote: main is not at this PR's verified merge; skipping worktree splits" >&2
    return 0
  fi
  changed="$(git -C "$wt" diff --name-only "$merged_commit^1" "$merged_commit" 2>/dev/null || true)"
  [ -n "$changed" ] || {
    echo "splits promote: could not resolve the merged commit's changed files" >&2
    return 0
  }
  positions="$(printf '%s\n' "$changed" | (cd "$wt" && "$py" -m src.scripts.scope_positions) 2>/dev/null || true)"
  if [ -z "$positions" ]; then
    echo "splits promote: merge did not touch splits-affecting code" >&2
    return 0
  fi
  for f in train val test; do
    if ! cmp -s "$wt_splits/$f.parquet" "$parent_splits/$f.parquet" 2>/dev/null; then
      mkdir -p "$parent_splits"
      if cp -f "$wt_splits/$f.parquet" "$parent_splits/$f.parquet"; then
        copied=$((copied + 1))
      fi
    fi
  done
  if [ "$copied" -gt 0 ]; then
    echo "splits promote: copied $copied parquet(s) from $wt_splits to $parent_splits (merge touched: $positions)"
  else
    echo "splits promote: parent splits already in sync with the worktree" >&2
  fi
  return 0
}

# Codex and Gemini normalize both command fields before handing off to Claude.
agent_hooks_pre_pr() {
  local root="$1" input="$2" jq_bin="$3" cmd
  cmd=$(printf '%s' "$input" | "$jq_bin" -r '.tool_input.CommandLine // .tool_input.command // empty')
  agent_hooks_command_invokes_gh_pr_subcommand create "$cmd" || return 0
  if [ ! -x "$root/.claude/hooks/pre-pr.sh" ]; then
    echo "Missing .claude/hooks/pre-pr.sh. Run ruff, format check, pytest -m unit and benchmark freshness manually." >&2
    return 2
  fi
  CLAUDE_PROJECT_DIR="$root" "$root/.claude/hooks/pre-pr.sh" <<<'{"tool_input":{"command":"gh pr create"}}'
}

agent_hooks_json_context() {
  # shellcheck disable=SC2016
  "$3" -n --arg event "$1" --arg ctx "$2" '{
    hookSpecificOutput: {hookEventName: $event, additionalContext: $ctx}
  }'
}

agent_hooks_post_merge() {
  local root="$1" jq_bin="$2" merged_commit status
  merged_commit="$(agent_hooks_merged_pr_commit "$root" "$jq_bin")" || return 0
  status="$(
    agent_hooks_refresh_parent_main "$root"
    agent_hooks_promote_worktree_splits "$root" "$merged_commit"
  )"
  if [ -n "$status" ]; then
    agent_hooks_json_context "PostToolUse" "$status" "$jq_bin"
  fi
}

# --- gh pr subcommand tokenizer (the safety-critical destructive-action gate) ---

# Strip leading assignments and an optional env wrapper before matching argv.
agent_hooks_pr_subcommand_segment_matches() {
  local subcmd="$1" arg
  shift
  while [[ "${1:-}" =~ ^[A-Za-z_][A-Za-z0-9_]*=.*$ ]]; do
    shift
  done
  case "${1:-}" in
    env | */env)
      shift
      while [ "$#" -gt 0 ]; do
        case "$1" in
          -u | --unset | -C | --chdir | -S | --split-string)
            [ "$#" -ge 2 ] || return 1
            shift 2
            ;;
          -* | *=*) shift ;;
          *) break ;;
        esac
      done
      ;;
  esac

  [ "$#" -ge 3 ] || return 1
  case "$1" in
    gh | */gh) ;;
    *) return 1 ;;
  esac
  [ "$2" = pr ] && [ "$3" = "$subcmd" ] || return 1

  # Skip help for best-effort merge housekeeping only. For create, a flag
  # value such as `--title --help` must still pass through the gate.
  if [ "$subcmd" = merge ]; then
    shift 3
    for arg in "$@"; do
      case "$arg" in
        --help | -h) return 1 ;;
      esac
    done
  fi
  return 0
}

# Match actual shell segments, not quoted arguments or comments. Heredoc bodies
# are not parsed, so a literal command line in one can still match (#893/#894).
agent_hooks_command_invokes_gh_pr_subcommand() {
  local subcmd="$1"
  local cmd="$2"
  local ch quote="" token=""
  local escaped=0
  local in_comment=0
  local -a words=()
  local i

  for ((i = 0; i < ${#cmd}; i++)); do
    ch="${cmd:i:1}"

    if [ "$in_comment" -eq 1 ]; then
      [ "$ch" = $'\n' ] || continue
      in_comment=0
    fi

    if [ "$escaped" -eq 1 ]; then
      token+="$ch"
      escaped=0
      continue
    fi

    if [ -n "$quote" ]; then
      if [ "$ch" = "$quote" ]; then
        quote=""
      elif [ "$quote" = '"' ] && [ "$ch" = "\\" ]; then
        escaped=1
      else
        token+="$ch"
      fi
      continue
    fi

    case "$ch" in
      "\\")
        escaped=1
        ;;
      "'" | '"')
        quote="$ch"
        ;;
      "#")
        if [ -z "$token" ]; then
          in_comment=1
        else
          token+="$ch"
        fi
        ;;
      " " | $'\t' | $'\r' | $'\n' | ";" | "|" | "&")
        if [ -n "$token" ]; then
          words+=("$token")
          token=""
        fi
        case "$ch" in
          " " | $'\t' | $'\r') continue ;;
        esac
        if [ "${#words[@]}" -gt 0 ] && agent_hooks_pr_subcommand_segment_matches "$subcmd" "${words[@]}"; then
          return 0
        fi
        words=()
        ;;
      *)
        token+="$ch"
        ;;
    esac
  done

  if [ -n "$token" ]; then
    words+=("$token")
  fi

  [ "${#words[@]}" -gt 0 ] && agent_hooks_pr_subcommand_segment_matches "$subcmd" "${words[@]}"
}

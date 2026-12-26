#!/usr/bin/env bash
# Shared, provider-neutral helpers for the agent hook libs.
#
# Each provider extracts its event data before calling the shared helpers.
# Keep path containment, formatting, PR command detection and merge housekeeping
# here so the same safety checks apply independently of the invoking agent.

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

# Resolve aliases and dot segments before comparing a tool path to a worktree.
agent_hooks_abs_path() {
  local py="${3:-}"
  [ -n "$py" ] || py="$(agent_hooks_find_python)" || return 1
  "$py" -c 'import os, sys
sys.stdout.reconfigure(newline="\n")
path = os.path.normcase(os.path.realpath(os.path.join(sys.argv[1], sys.argv[2])))
print(path.replace(os.sep, "/"))' "$1" "$2"
}

# Accept path arguments directly, or read a provider's line-oriented patch list.
# Resolve from the event directory and stay inside the active checkout.
agent_hooks_format_python() {
  local root cwd="$2" py parent checkout ruff="" file abs seen=""
  py="$(agent_hooks_find_python)" || return 0
  root="$(agent_hooks_abs_path "$1" . "$py")" || return 0

  # Worktrees often share the main checkout's environment. Match pre-pr.sh
  # on both Unix and Windows, falling back to PATH if neither has Ruff.
  parent="$(agent_hooks_main_worktree "$root")"
  for checkout in "$root" "$parent"; do
    [ -n "$checkout" ] || continue
    for file in "$checkout/.venv/bin/ruff" "$checkout/.venv/Scripts/ruff.exe"; do
      if [ -x "$file" ]; then
        ruff="$file"
        break 2
      fi
    done
  done
  [ -n "$ruff" ] || ruff="$(command -v ruff)" || return 0

  shift 2
  if [ "$#" -eq 0 ]; then
    while IFS= read -r file; do
      set -- "$@" "$file"
    done
  fi
  for file in "$@"; do
    [[ "$file" == *.py ]] || continue
    abs="$(agent_hooks_abs_path "$cwd" "$file" "$py")" || continue
    [[ "$abs" == "$root"/* && -f "$abs" ]] || continue
    [[ "$seen" == *$'\n'"$abs"$'\n'* ]] && continue
    seen+=$'\n'"$abs"$'\n'
    # Same-size rewrites can share a timestamp, invalidating cache hits.
    "$ruff" format --no-cache "$abs" </dev/null >/dev/null 2>&1 || true
  done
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

# Extract the shell command from a run_shell_command tool call's hook JSON
# (.tool_input.command). jq when available; python3 fallback so jq-less boxes keep
# the command-gated hooks armed.
agent_hooks_tool_command() {
  local input="$1"
  local jq_bin="$2"
  if [ -n "$jq_bin" ]; then
    printf '%s' "$input" | "$jq_bin" -r '.tool_input.CommandLine // .tool_input.command // empty' 2>/dev/null || true
  elif command -v python3 >/dev/null 2>&1; then
    printf '%s' "$input" | python3 -c 'import json, sys
try:
    ti = json.load(sys.stdin).get("tool_input") or {}
except Exception:
    sys.exit(0)
print(ti.get("CommandLine") or ti.get("command") or "")' 2>/dev/null || true
  fi
}

# --- gh pr subcommand tokenizer (the safety-critical destructive-action gate) ---

agent_hooks_is_env_assignment() {
  [[ "$1" =~ ^[A-Za-z_][A-Za-z0-9_]*=.*$ ]]
}

# Return 0 iff a `gh` argv tail ($@) asks for usage (`--help` / `-h`).
agent_hooks_args_request_help() {
  local word
  for word in "$@"; do
    case "$word" in
      --help | -h) return 0 ;;
    esac
  done
  return 1
}

# Given an expected `gh pr` subcommand ($1) and a command segment's argv words
# ($2..), return 0 iff the segment invokes `gh pr <subcommand>` (after skipping
# leading `VAR=val` assignments and an `env [opts]` wrapper).
agent_hooks_pr_subcommand_segment_matches() {
  if [ "$#" -lt 1 ]; then
    return 1
  fi
  local subcmd="$1"
  shift

  if [ "$#" -eq 0 ]; then
    return 1
  fi

  local -a words=("$@")
  local idx=0

  while [ "$idx" -lt "${#words[@]}" ] && agent_hooks_is_env_assignment "${words[$idx]}"; do
    idx=$((idx + 1))
  done

  if [ "$idx" -lt "${#words[@]}" ]; then
    case "${words[$idx]}" in
      env | */env)
        idx=$((idx + 1))
        while [ "$idx" -lt "${#words[@]}" ]; do
          case "${words[$idx]}" in
            -u | --unset | -C | --chdir | -S | --split-string)
              idx=$((idx + 2))
              ;;
            -*)
              idx=$((idx + 1))
              ;;
            *=*)
              idx=$((idx + 1))
              ;;
            *)
              break
              ;;
          esac
        done
        ;;
    esac
  fi

  if [ $((idx + 2)) -ge "${#words[@]}" ]; then
    return 1
  fi

  case "${words[$idx]}" in
    gh | */gh) ;;
    *) return 1 ;;
  esac

  [ "${words[$((idx + 1))]}" = "pr" ] && [ "${words[$((idx + 2))]}" = "$subcmd" ] || return 1

  # `gh pr merge --help` / `-h` prints usage and merges nothing, so the
  # best-effort post-merge hooks skip it. The check is word-based: a flag value
  # spelled `--help` (`--subject --help`) is skipped too, which costs only that
  # upkeep here but would bypass a gate, so `create` stays strict.
  if [ "$subcmd" = merge ] && agent_hooks_args_request_help "${words[@]:$((idx + 3))}"; then
    return 1
  fi
  return 0
}

# Back-compat wrapper: `gh pr create` segment matcher (named in tests/comments).
agent_hooks_pr_create_segment_matches() {
  agent_hooks_pr_subcommand_segment_matches create "$@"
}

# Return 0 iff `cmd` ($2) actually invokes `gh pr <subcommand>` ($1) at the top
# level. Strips single-/double-quoted strings, backslash escapes, and `#`
# comments, and splits on `; | & && || newline` so quoted/argument/heredoc
# occurrences do not match.
agent_hooks_command_invokes_gh_pr_subcommand() {
  local subcmd="$1"
  local cmd="$2"
  local ch next quote="" token=""
  local escaped=0
  local in_comment=0
  local -a words=()
  local i

  for ((i = 0; i < ${#cmd}; i++)); do
    ch="${cmd:i:1}"

    if [ "$in_comment" -eq 1 ]; then
      if [ "$ch" = $'\n' ]; then
        in_comment=0
        if [ "${#words[@]}" -gt 0 ] && agent_hooks_pr_subcommand_segment_matches "$subcmd" "${words[@]}"; then
          return 0
        fi
        words=()
      fi
      continue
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
      $'\n')
        if [ -n "$token" ]; then
          words+=("$token")
          token=""
        fi
        if [ "${#words[@]}" -gt 0 ] && agent_hooks_pr_subcommand_segment_matches "$subcmd" "${words[@]}"; then
          return 0
        fi
        words=()
        ;;
      " " | $'\t' | $'\r')
        if [ -n "$token" ]; then
          words+=("$token")
          token=""
        fi
        ;;
      ";" | "|")
        if [ -n "$token" ]; then
          words+=("$token")
          token=""
        fi
        if [ "${#words[@]}" -gt 0 ] && agent_hooks_pr_subcommand_segment_matches "$subcmd" "${words[@]}"; then
          return 0
        fi
        words=()
        if [ "$ch" = "|" ]; then
          next="${cmd:$((i + 1)):1}"
          if [ "$next" = "|" ]; then
            i=$((i + 1))
          fi
        fi
        ;;
      "&")
        if [ -n "$token" ]; then
          words+=("$token")
          token=""
        fi
        if [ "${#words[@]}" -gt 0 ] && agent_hooks_pr_subcommand_segment_matches "$subcmd" "${words[@]}"; then
          return 0
        fi
        words=()
        next="${cmd:$((i + 1)):1}"
        if [ "$next" = "&" ]; then
          i=$((i + 1))
        fi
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

agent_hooks_command_invokes_gh_pr_create() {
  agent_hooks_command_invokes_gh_pr_subcommand create "$1"
}

agent_hooks_command_invokes_gh_pr_merge() {
  agent_hooks_command_invokes_gh_pr_subcommand merge "$1"
}

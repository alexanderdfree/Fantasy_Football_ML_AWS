# Local environment and validation gates

## Environment (macOS / worktree / venv / pytest)

1. **Select the interpreter.** Follow [Setup](../SETUP.md#install). The
   [pre-PR hook](../.claude/hooks/pre-pr.sh) looks in the current checkout's
   `.venv`, then the main worktree's `.venv`, then `PATH`. An activated base
   environment may lose to either venv. Use the absolute interpreter path in
   a worktree. Symlinking `.venv` can break package resolution.
2. **Target installs explicitly.** Plain `uv venv` does not seed pip. Use
   `uv pip install --python <venv>/bin/python` with the manifest and index
   strategy from Setup, or seed pip deliberately. Use the
   corresponding `Scripts/python.exe` on Windows. For isolated tools, use
   `uv run --with`. If packages change unexpectedly, identify the affected
   environment before reinstalling.
3. **Check data paths before linking.** For a fresh checkout, reuse the main
   worktree's ignored `data/raw` and `data/splits` only when the local paths
   are missing or confirmed empty. Preserve populated directories. The
   [Codex launcher](../scripts/codex-fresh-worktree.sh) and
   [Claude bootstrap](../.claude/hooks/session-start.sh) handle this on supported
   startup paths. For manual setup, locate the main checkout in the first
   entry of `git worktree list --porcelain`.
4. **Check where writes land.** A symlink shares writes with the parent.
   Use isolated local paths for a rebuild. Stale linked splits can cause a
   missing-whitelist `KeyError` (#656). Pipeline-time features are absent
   from raw splits by design, so compare the prepared frame and effective
   configuration. Synthetic tests can cover unrelated logic.

New hooks that resolve tools should follow the same worktree search order,
including both `bin/` and `Scripts/` layouts. A checkout-only search can
silently skip formatting (#1232, #1241). Claude, Codex and Gemini delegate
to [agent_hooks_format_python](../scripts/agent-hooks-lib.sh), which also
limits edits to Python files in the active checkout.

## Troubleshooting test runs

- Start with the [targeted tests](experiments.md#running-code). For a stall
  with no pytest summary, rerun the suspect file in isolation.
- For a suite-only failure, reproduce the suspected polluter followed by the
  failing test in one process with `pytest -n 0 path/to/first.py path/to/second.py`.
  Check fixtures and caches before attributing the failure to xdist or copying
  real data. [Root conftest](../conftest.py) isolates loader writes.
  [Test fixtures](../tests/conftest.py) stub missing schedules and flag writes
  to real `data/raw`. Fix leaks at the source, as in the
  [test-order incident](../todo/fixed-archive/fixed-xdist-race-unit-flake-from-import-copies-of-load-schedules-bypassed-th-c98863be.md).
- Stock macOS lacks GNU `timeout`. Piping output to `tail` can hide a failure
  without `pipefail`. Redirect logs to a temporary file, preserve the command's
  exit status and verify the expected output.

## Benchmark evidence

The [gate evaluator](../src/scripts/pre_pr_bench_check.py) compares the
`code_fingerprints` in `benchmark_history/*.json` with the committed code.
[Fingerprinting](../src/scripts/bench_fingerprint.py) uses tracked files
on disk at benchmark time and Git blobs from `HEAD` at review time. A rebase,
stash or checkout that only changes timestamps leaves this evidence valid.

- Stage new pipeline files **before** benchmarking so they enter the manifest.
- Rerun affected benchmarks after editing a gated file. The hook's AST check
  exempts a file only if the entire base-to-head diff is inert. Even adding a
  comment to a substantive change alters the fingerprint.
- A passing hook does not replace [production validation](validation.md#production-path).

## Documentation paths

Keep handoffs and plans at the root or in tracked `todo/`, linked from
[TODO.md](../TODO.md). `.claude/plans/` is ignored. The dashboard publishes
wiki sources and [deployment filters](../.github/workflows/deploy.yml)
include `docs/**`, `README.md`, `SETUP.md` and `TODO.md`. Use the
[docs-only exception](delivery.md#docs-only-exception) only where eligible.

When splitting or renaming a file, search for the old path in tests, workflows
and provider hooks. Update references and allowlists in the same PR, stage
new tracked files before tests that enumerate them, and verify old links (#661).

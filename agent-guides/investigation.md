# Investigation and communication

<a id="verification-audit-communication"></a>
<a id="verification-audit--communication"></a>

## Verify behavior and effective state

- **Run the check.** To establish a property for every position, exercise
  each position and inspect the pass and skip counts. In May 2026 a stale
  `LOSS_WEIGHTS` lookup led to `pytest.skip()` for every position. Run the
  test before and after replacing a defensive skip with an assertion.
  A symbol search can miss keyword forms such as `loss_weights=`.
- **Check the highest-risk case.** Include the user's example and the case
  where the effect should be largest. Trace defaults, environment variables,
  runtime configuration and overrides. A Batch `submit_job(...)` override
  can change the resources a job actually receives.
- **Find all callers.** For an endpoint, search for both the route and the
  handler name, such as `/health` and `def health`. For a repository sweep,
  inventory all matches before excluding categories. Save long results to
  a file. Filtering too early hid user-facing wiki references in #637.
- **Match the source to the claim.** Check the installed environment for the
  version in use and PyPI release metadata at `pypi.org/pypi/<pkg>/<version>/json`
  for published requirements such as `requires_python`. Check the filesystem
  for local or untracked files, including the parent checkout when relevant.
  Use [remote-state checks](delivery.md#worktree-workflow) for shipped files.
- **Trace outputs through publication.** A reset or replacement between file
  creation and upload can remove an artifact. Verify the final contents.
  If tool output is garbled or truncated, repeat a narrow query and check
  its exit status before reporting a measurement or success (#622).
- **Check hook and skill triggers.** Verify the active runtime invokes the
  expected path. For a command parser that gates a PR or destructive action,
  document gaps such as heredoc bodies inline and add regression coverage in
  the shared pytest shard. See the [Claude](../.claude/hooks/lib.sh) and
  [Codex](../.codex/hooks/lib.sh) parsers (#893, #894), the
  [tokenizer tests](../tests/hooks/test_pr_tokenizer.py) and
  [Codex hook tests](../tests/scripts/test_codex_hooks.py) (#1232, #1241).

For data and model investigations, follow [production validation](validation.md#production-path).

## Scope and pending decisions

- **Identify the goal.** A requested pre-PR check and a sign-off before
  merge can refer to one approval point. Clarify the intended point before
  adding gates (#642).
- **Validate a tentative approach.** Before building a new subsystem from a
  suggestion, compare two or three options, recommend one and confirm the
  choice. Existing patterns are one factor. The memory-sync design compared
  S3, a private git repository and file sync (#686).
- **Respect pending decisions.** Hold dependent force-pushes, workflow
  dispatches, Batch submissions and merges until the decision arrives.
  A parallel dispatch got ahead of a planning decision in #1214. After a
  resume, check `git log origin/main..HEAD` and `gh run list` for work already
  completed or in flight before asking again.
- **Explain blockers.** If requested work proves infeasible, explain why
  and offer options before narrowing scope (#273). When a gate blocks a
  change, weigh satisfying the gate, fixing it or using a documented and
  authorized exception. Never bypass it silently.

## Superseded guidance

When a feature changes, search active guidance and plans for its old name
and recommendation. Use `git grep -i <feature> -- docs/ TODO.md todo/ agent-guides/`
and check any other affected callers or mirrors. Correct stale prescriptions
under the [delivery workflow](delivery.md#pr-and-merge-gates). Retain dated
results and the project's convention for pending PR references.

For example, #1175 removed the opponent-defense branch. A second pass found
[RB feature history](../docs/rb_feature_history.md) still recommending it
and corrected that advice in #1184.

### [FIXED] A practice cutoff could retain a withdrawn projection

- **Files** — `src/analysis/practice_cutoffs.py`, `src/prediction/upcoming.py`, `src/artifacts/practice_archive.py`, `src/data/practice_reports.py`, `src/features/practice_context.py` and related tests (PR #1634, `eb547670`).
- **What** — The draft evaluator picked the latest projection for each player independently. That kept a ruled-out player in the comparison after a newer team forecast removed them. The builder could also pair new observations with an unrelated on-disk forecast after a failed upload.
- **Fix** — Select each team's full latest eligible forecast at the game cutoff. Verify the cached input signature before pairing observations. Use current pregame depth ranks for starter labels and filter both practice feeds to the regular season.
- **Lesson** — A missing player in a replacement forecast can be a withdrawal. Regression tests must include removals as well as forecast revisions.

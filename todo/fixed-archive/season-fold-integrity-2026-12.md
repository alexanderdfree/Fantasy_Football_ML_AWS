### [FIXED] Inner folds inherited later-season training rules and game histories lacked key checks

- **Files** include `src/training/ridge_folds.py`, `src/shared/pipeline.py`,
  `src/tuning/search_protocol.py`, `src/data/identity.py`, `src/data/loader.py`
  and `src/features/engineer.py`. Investigation started on `3b670f04`, using
  local release `f7741440` produced at `6d67c987`.
- **What happened.** The outer training filter removed 404 of 2,688 QB
  validation rows and 38 of 1,636 K rows in internal Ridge folds. K LightGBM
  tuning inherited the same missing games. Pooled training imputations also
  crossed the inner boundary, including a D/ST mean derived from points allowed.
  A duplicated player-week could also place the current game in its own
  history. [PR #1681](snap-history-2026-12.md) corrected the snap identities
  and team-aware join that exposed this risk in the 2017 Minnesota data.
- **Fix.** Build each chronological fold from unfiltered inputs, fit transforms
  on that training population and share each prepared basis across candidates.
  Check all enrichment joins for fan-out and require unique player- or
  team-week keys before rolling features and attention histories. Preserve
  debut and prior carries independently of the current fit window.
- **Lesson.** Compare identities, verify the evaluation population and perturb
  future data inside the inner loop. Aggregate counts and clean outer splits
  cannot test these properties.

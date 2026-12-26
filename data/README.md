# data/

Start with [data setup](../SETUP.md#first-time-data-pull-and-split). Local
`raw/` and `splits/` directories are [ignored by Git](../.gitignore). A worktree
may share them with another checkout. Check where they point before rebuilding.

## Data access entry points

- **Reproduce a run.** [Release hydration](../src/data/release.py) verifies a
  single release of raw inputs and splits. Keep pinned history read-only. Mixing
  new splits with an older raw cache can change features even if the columns match.
- **Build new inputs.** In an isolated checkout with clean, unpinned directories,
  `python -m src.data.build` runs the [producer](../src/data/build.py). It loads
  and [preprocesses](../src/data/preprocessing.py) data, builds
  [features](../src/features/engineer.py), writes the three splits, prepares
  auxiliary inputs and seals the release locally. Publication is separate.
- **Check a split.** [Season settings](../src/config.py) reserve 2012 for context.
  The default [temporal split](../src/data/split.py) uses regular-season rows
  from 2013–2023 for training, 2024 for validation and 2025 for testing.
  [ADR-0026](../docs/adr/0026-coherent-training-data-releases.md) describes
  release identity, completeness and replay.

## Data sources

- The [loader](../src/data/loader.py) joins weekly statistics, rosters, schedules,
  snap counts, injuries and depth charts. The [nflverse adapter](../src/data/nfl_source.py)
  normalizes source columns. A fresh release shares each season's play-by-play
  download across red-zone, defensive scoring and kicker calculations. Each
  projection still has its own [replay check](../tests/data/test_refresh_sources.py).
- [Grouped windows](../src/features/windows.py) shift the input statistics once
  and restrict each lookback to its group. The caller supplies chronological
  rows and chooses the keys, including team stints for player form and
  cross-season history for kickers. [Window tests](../tests/test_refresh_windows.py)
  compare the results with independent pandas calculations.
- [Schedule features](../src/shared/weather_features.py) join game-level weather
  and betting lines to team-weeks. The [original design](../docs/archive/design_weather_and_odds.md)
  records the feature rationale.
- The [upcoming-week builder](../src/prediction/upcoming.py) uses a
  [separate mutable cache](../src/data/live_build.py) for current information
  while preserving the historical release.

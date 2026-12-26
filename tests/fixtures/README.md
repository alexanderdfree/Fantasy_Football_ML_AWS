# Test Fixtures

These committed samples let the [weekly loader](../test_loader_contract.py)
and [NFL.com parser](../test_nflcom_loader.py) tests run offline. They cover
specific schema requirements. The upstream feeds can change independently.

## `weekly_2023_w1.parquet`

This sample captures Week 1 of the 2023 regular season. It retains the 57
columns present at capture, including `position`, `snap_pct`, `practice_status`,
`game_status` and `depth_chart_rank`. The test's `REQUIRED_COLUMNS` defines the
minimum contract and permits additional columns.

The 2026-04-16 capture used the historical
`data/raw/weekly_2012_2025.parquet` cache and the
[loader's](../../src/data/loader.py) roster, snap, injury and depth joins.
The 38 KB file contains 32 rows sampled with seed 42 (10 WR, 8 QB, 8 RB and 6 TE).

## How to regenerate

To refresh the weekly sample deliberately, use a checkout with the
[configured data inputs](../../SETUP.md#first-time-data-pull-and-split). Run
the following Python from the repository root. The default season range
uses the full cache. Requesting `[2023]` alone selects a different cache key.
An unpinned loader may contact data providers on a cache miss.

```python
import pandas as pd
from src.data.loader import load_raw_data

df = load_raw_data()

w1 = df[(df["season"] == 2023) & (df["week"] == 1)].copy()
w1.attrs = {}  # clear non-serialisable schedules attr set by the loader

positions_to_sample = {"QB": 8, "RB": 8, "WR": 10, "TE": 6}
parts = []
for pos, n in positions_to_sample.items():
    sub = w1[w1["position"] == pos].sort_values("fantasy_points", ascending=False).head(n * 2)
    sub = sub.sample(n=min(n, len(sub)), random_state=42)
    sub.attrs = {}
    parts.append(sub)

fixture = pd.concat(parts, ignore_index=True)
fixture = fixture.sort_values(["position", "player_id"]).reset_index(drop=True)
fixture.to_parquet("tests/fixtures/weekly_2023_w1.parquet", compression="snappy")
```

Review the shape, columns, positions and file size against the capture above.
Update the capture notes if replacing the fixture. Run
`python -m pytest -m unit tests/test_loader_contract.py tests/test_nflcom_loader.py`.

## `nflcom_QB_projected_sample.csv`

The mock fetch returns these QB projections to the
[NFL.com parser](../../src/data/nflcom_loader.py). NFL.com offense is excluded
from [expert grading](../../docs/adr/0024-fair-comparison-and-evaluation-cohorts.md).

The [CSV](nflcom_QB_projected_sample.csv) contains five QB rows and a header
(about 0.7 KB). It covers player identity, passing, rushing and receiving
splits, return scores, fumbles, two-point conversions, projected and actual
points, ranks and projection differences.

## Size cap policy

Fixtures must be **under 100 KB** each. If a fixture grows beyond that, move
it to Git LFS rather than committing directly to the repo.

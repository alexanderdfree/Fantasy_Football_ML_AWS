### [FIXED] Missing prior QB ratings were treated as measured zeros

**Files** — `src/qb/features.py`, `tests/qb/test_features.py` (a22433a0, #1521)
and `src/prediction/frames.py` (983d5e19).

**What** — The QB whitelist includes `prior_season_mean_qbr_total` but the
position-specific fill list omitted it. The final zero fill affected returning
players as well as players with no prior games.

**Fix** — Use the existing fitted training mean for missing prior QBR. Keep
measured zero, prior games and points added unchanged. On the local replay,
1,135 of 5,954 training rows, 157 of 682 validation rows and 156 of 687 test
rows needed a fill. The observed training mean was 55.309567. All four saved
families recorded it. Replaying the fitted state after changing historical
ratings preserved the filled test values.

QB weights from before the bundle format have no saved imputation values.
For those weights the prediction loader keeps the historical zero fill.
Replaying the same seed-42 zero-fill weights with and without the original
bundle descriptors gave identical prior ratings and identical PPR predictions
on all 687 test rows for Ridge, NN, attention and LightGBM. Bundled weights
continue to use their own saved preprocessing.

**Results** — LightGBM's MAE increased in every seed. The missing-QBR
subgroup's LightGBM bias rose from +1.1707 to +1.2656. Ridge improved
slightly. These results do not establish a general accuracy improvement.

Both arms used the same corrected snap-history splits, production QB recipe,
eager CPU fits and seeds 42, 123 and 7. The keys, raw targets and 104 other
selected features matched exactly in each split. The first comparison used Python
3.12.3, NumPy 2.5.3 and pandas 3.0.6. Repeating all six fits after #1667
and again after #1682 with NumPy 2.5.5 and pandas 3.1.2 reproduced every reported MAE
delta below to four decimal places.
Metrics below use the same projected components on both sides of each
regular-season 2025 player-week. Deltas are mean fill minus zero fill,
with the sample standard deviation of the paired differences.

| Cohort | Model | Rows | Δ MAE | Δ RMSE | Δ signed bias |
|---|---|---:|---:|---:|---:|
| All | Ridge | 687 | -0.0032 ±0.0000 | -0.0056 ±0.0000 | +0.0090 ±0.0000 |
| All | NN | 687 | +0.0056 ±0.0143 | -0.0128 ±0.0119 | -0.1068 ±0.2037 |
| All | Attention NN | 687 | +0.0003 ±0.0070 | -0.0266 ±0.0172 | +0.0522 ±0.0473 |
| All | LightGBM | 687 | +0.0402 ±0.0137 | +0.0157 ±0.0034 | +0.0280 ±0.0507 |
| Missing QBR | Ridge | 156 | -0.0053 ±0.0000 | -0.0070 ±0.0000 | -0.0201 ±0.0000 |
| Missing QBR | NN | 156 | +0.0722 ±0.1362 | +0.0092 ±0.1067 | +0.1858 ±0.2665 |
| Missing QBR | Attention NN | 156 | -0.0263 ±0.1428 | -0.0389 ±0.1710 | +0.0758 ±0.1564 |
| Missing QBR | LightGBM | 156 | +0.0687 ±0.0182 | +0.0098 ±0.0134 | +0.0949 ±0.0332 |
| Observed QBR | Ridge | 531 | -0.0025 ±0.0000 | -0.0053 ±0.0000 | +0.0175 ±0.0000 |
| Observed QBR | NN | 531 | -0.0140 ±0.0228 | -0.0184 ±0.0392 | -0.1928 ±0.3411 |
| Observed QBR | Attention NN | 531 | +0.0081 ±0.0509 | -0.0238 ±0.0642 | +0.0452 ±0.0838 |
| Observed QBR | LightGBM | 531 | +0.0318 ±0.0141 | +0.0172 ±0.0051 | +0.0083 ±0.0592 |
| Missing with prior games | Ridge | 46 | -0.0144 ±0.0000 | -0.0202 ±0.0000 | -0.0577 ±0.0000 |
| Missing with prior games | NN | 46 | +0.0721 ±0.1339 | -0.0029 ±0.0954 | +0.1531 ±0.1141 |
| Missing with prior games | Attention NN | 46 | -0.0279 ±0.0964 | -0.0316 ±0.1309 | +0.0599 ±0.1760 |
| Missing with prior games | LightGBM | 46 | +0.0648 ±0.0552 | -0.0285 ±0.1064 | +0.1105 ±0.0545 |
| Missing without prior games | Ridge | 110 | -0.0014 ±0.0000 | -0.0027 ±0.0000 | -0.0044 ±0.0000 |
| Missing without prior games | NN | 110 | +0.0723 ±0.1500 | +0.0133 ±0.1202 | +0.1994 ±0.3311 |
| Missing without prior games | Attention NN | 110 | -0.0257 ±0.2081 | -0.0414 ±0.2136 | +0.0824 ±0.2953 |
| Missing without prior games | LightGBM | 110 | +0.0703 ±0.0468 | +0.0232 ±0.0552 | +0.0884 ±0.0418 |

**Lesson** — Check the imputation path at the fitted model boundary. A
missing rate can have a different meaning from a missing volume statistic.

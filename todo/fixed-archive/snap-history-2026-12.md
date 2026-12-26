### [FIXED] Snap history conflated players and lacked the available 2012 season

**Files** — `src/data/identity.py`, `src/data/loader.py`, `src/data/participation.py`,
`src/data/preprocessing.py`, `src/data/nfl_source.py` and
`.github/workflows/refresh-splits.yml` (64cdb5cd).

**What** — Selecting the first GSIS ID for a conflicting PFR key assigned
Kyle Carter's participation to David Morgan in Minnesota's 2017 weeks 15–17.
That doubled three training rows. The crosswalk's ESPN column also confused
Harris and Ripkowski in 2015. Even after resolving those identities, joining
on ID and week alone could multiply a weekly record across clubs.
Separately, the legacy 2012 snap-count files had no observations (#1567).

**Fix** — Use only unambiguous primary matches. Resolve the rest against
independent roster evidence. Use player-week evidence to recover a missing team
only when the known teams agree. When a missing statistical row has several
possible clubs, require an independent, unique weekly roster match before
restoring the appearance. Normalize historical roster aliases before checking
uniqueness. Blank club names and missing opponents in duplicate records cannot
erase a uniquely identified matchup (11706879). A restored appearance requires
a positive count attached to the club. Check the opponent against the weekly
matchup before restoring the row (940ec182). Match the normalized team and
reject conflicting rates for the same key. The release replay tests check
that Morgan and Carter retain separate games, observed zero remains zero,
and ambiguous evidence leaves a missing rate.

Review found that a zero-stat game could disappear after a rate conflict.
When every source row confirms positive offensive snaps, retain the game
through preprocessing without inventing a rate. Consume the participation
flag before feature engineering.
Ignore missing duplicates when a single measured rate exists.
All 96,736 preprocessed rows matched exactly on the replayed inputs before
and after this correction.

The [alternate 2012 Parquet](https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_new_2012.parquet)
and [CSV](https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_new_2012.csv)
agreed on all 23,832 rows. The verified Parquet SHA-256 is
`9e65092e6cbe6f93b6539b41c5dae8d130ca5ff467610143f5ae71530d91a553`.
Before changing the pin, compare both formats, verify unique native GSIS
player-weeks and resolve every identity through the production bridge with
metadata. Match both teams, season, week and game type against the schedule.
Reconcile snap counts and rates, including missing values and observed zeros.

The source covered 267 games, including all 256 regular-season games.
The replay matched all native identities and all 5,668 skill-position
player-weeks with positive offensive snaps. It restored 594 appearances in
2012 and retained 204 observed zero-snap rows. The 324,611 later source
rows and their column types were unchanged. The alternate 2013 file had two
extra rows, so the supplement is confined to 2012. Training begins in 2013.

Only a main-branch refresh can open or resolve a main-branch data alert.
The recovery message identifies the confirmed S3 release and source commit.
An error after publication still raises an alert without implying the upload
failed or that the separate rollout finished.

**Lesson** — Validate both the source identities and the cardinality of the
final join. Retain each release's original coverage during replay.

#### Reproduction and scope

Three local builds isolated the original release, the crosswalk correction,
and the combined correction with the supplement. The loader, preprocessing
and team data matched exactly before and after the #1672 migration on the
same 162 files. The comparison checked 262,300 raw rows, 96,736 preprocessed
rows and 7,658 team rows using pandas 3.1.2. No raw or preprocessed
player-week key repeated. The team check excluded 228 inconsistent postseason
snap matches and lost no regular-season observations.

The combined training split had 75,545 rows. Carter's three games replaced
the repeated Morgan rows. The supplement changed prior-season context on
5,073 rows from 2013. The 7,385 validation rows and 7,417 test rows matched
byte for byte across builds before positional preparation.

| Position | Changed training inputs on shared keys | Changed validation inputs | Changed test inputs |
|---|---:|---:|---:|
| QB | 458 | 0 | 0 |
| RB | 8,431 | 623 | 738 |
| WR | 9,807 | 728 | 808 |
| TE | 7,442 | 665 | 595 |
| K | 0 | 0 | 0 |
| DST | 0 | 0 | 0 |

Every validation and test input change was a train-fitted fill value.
No shared target changed. The corrected frames contained no duplicate keys
across all six positions and all three splits. The [profile](../../src/analysis/analysis_training_data_profile.py)
now distinguishes absent fields from all-null columns and test-only
observations (64cdb5cd). The older data-quality counts did not reproduce.

#### Paired pipeline validation

Production fits used seeds 42, 123 and 7, eager CPU, PPR scoring after raw-stat prediction, and the same Python 3.12 environment on both arms. The source release was `f7741440e29e476a69cee673d988cb21e94c8e6464395015b9444c25dda90f5c`. The control regenerated splits with the historical loader at #1589. The candidate corrected snap identity and join cardinality and added the verified 2012 observations. These comparisons describe their combined effect. They cannot isolate a contribution from one change.

The A/B harness fitted each position with its production configuration. QB and RB metrics came from saved fits after matching all bundle IDs. WR and TE used new fits on the completed builds because the initial runs overlapped source prewarming. Scoring uses the same components in actuals and predictions through the pipeline’s reporting path.

Both arms used pandas 3.0.6, NumPy 2.5.3 and scikit-learn 1.9.1. Main advanced during the builds and some final manifest source hashes changed. These are diagnostic replays only. The paired results predate the #1672 refactor. A separate fresh benchmark checks the final implementation and updated dependencies.

Each group reports mean MAE for the original and corrected fits across three seeds. Deltas are corrected minus original, with the sample standard deviation of paired differences. Positive error deltas indicate worse performance. Each comparison matched the sorted player, season, week and actual fantasy total across arms and seeds. No model was selected using these results.

The [separate CPU benchmark](../../benchmark_history/2026-12-26T06-10-28_e604ef66.json)
uses the updated project pins and the consolidated pipeline on the same
corrected splits. After #1682 the raw, team and preprocessed frames matched
exactly. The recorded MAE, RMSE and R² also matched for all four positions
in fresh benchmarks immediately before and after consolidation.

##### 2025 regular season

These are the evaluation rows from the production test split.

| Position | Model | Rows | Original MAE | Corrected MAE | Δ MAE ± SD | Δ RMSE ± SD | Δ signed bias ± SD |
|---|---|---:|---:|---:|---:|---:|---:|
| QB | Ridge | 687 | 5.7307 | 5.7327 | +0.0020 ± 0.0000 | +0.0000 ± 0.0000 | +0.0039 ± 0.0000 |
| QB | NN | 687 | 5.6484 | 5.6448 | -0.0036 ± 0.0091 | +0.0231 ± 0.0164 | +0.1281 ± 0.1037 |
| QB | Attention NN | 687 | 5.6717 | 5.6650 | -0.0066 ± 0.0326 | -0.0024 ± 0.0323 | +0.0551 ± 0.2506 |
| QB | LightGBM | 687 | 5.6581 | 5.6731 | +0.0150 ± 0.0187 | +0.0111 ± 0.0232 | +0.0090 ± 0.0524 |
| RB | Ridge | 1759 | 3.9776 | 3.9750 | -0.0026 ± 0.0000 | -0.0010 ± 0.0000 | -0.0044 ± 0.0000 |
| RB | NN | 1759 | 3.8814 | 3.8891 | +0.0077 ± 0.0184 | +0.0014 ± 0.0185 | -0.0415 ± 0.0687 |
| RB | Attention NN | 1759 | 3.8359 | 3.8195 | -0.0164 ± 0.0227 | -0.0254 ± 0.0825 | +0.0173 ± 0.1848 |
| RB | LightGBM | 1759 | 3.9847 | 3.9732 | -0.0115 ± 0.0209 | -0.0049 ± 0.0266 | -0.0049 ± 0.0129 |
| WR | Ridge | 2768 | 4.1172 | 4.1381 | +0.0208 ± 0.0000 | +0.0123 ± 0.0000 | +0.0567 ± 0.0000 |
| WR | NN | 2768 | 3.9461 | 3.9388 | -0.0073 ± 0.0192 | -0.0054 ± 0.0117 | +0.0267 ± 0.0127 |
| WR | Attention NN | 2768 | 3.8891 | 3.9322 | +0.0432 ± 0.0358 | +0.0219 ± 0.0094 | +0.1622 ± 0.2037 |
| WR | LightGBM | 2768 | 4.0277 | 4.0270 | -0.0007 ± 0.0026 | +0.0045 ± 0.0096 | +0.0097 ± 0.0183 |
| TE | Ridge | 1660 | 2.8524 | 2.8662 | +0.0138 ± 0.0000 | -0.0014 ± 0.0000 | +0.0515 ± 0.0000 |
| TE | NN | 1660 | 2.8382 | 2.8329 | -0.0053 ± 0.0049 | -0.0069 ± 0.0020 | +0.0068 ± 0.0148 |
| TE | Attention NN | 1660 | 2.8346 | 2.8256 | -0.0089 ± 0.0108 | +0.0155 ± 0.0446 | -0.0719 ± 0.1251 |
| TE | LightGBM | 1660 | 2.9478 | 2.9592 | +0.0114 ± 0.0067 | +0.0143 ± 0.0133 | +0.0125 ± 0.0116 |

##### 2013 players with prior games

The original split defines the players with recorded 2012 appearances. These 2013 rows were used in fitting. The saved models were reloaded to check their response on this training subgroup. These errors are in-sample diagnostics.

| Position | Model | Rows | Original MAE | Corrected MAE | Δ MAE ± SD | Δ RMSE ± SD | Δ signed bias ± SD |
|---|---|---:|---:|---:|---:|---:|---:|
| QB | Ridge | 458 | 5.9138 | 5.8844 | -0.0293 ± 0.0000 | -0.0026 ± 0.0000 | -0.3355 ± 0.0000 |
| QB | NN | 458 | 5.6089 | 5.6801 | +0.0712 ± 0.0497 | +0.0842 ± 0.0598 | +0.1829 ± 0.0766 |
| QB | Attention NN | 458 | 5.6574 | 5.7294 | +0.0721 ± 0.0948 | +0.0739 ± 0.1104 | +0.3087 ± 0.1172 |
| QB | LightGBM | 458 | 5.1219 | 5.1573 | +0.0355 ± 0.0838 | +0.0719 ± 0.1064 | -0.0578 ± 0.0262 |
| RB | Ridge | 1142 | 4.5577 | 4.5392 | -0.0185 ± 0.0000 | +0.0656 ± 0.0000 | -0.3620 ± 0.0000 |
| RB | NN | 1142 | 4.2688 | 4.3074 | +0.0386 ± 0.1137 | +0.1016 ± 0.1747 | -0.2488 ± 0.2271 |
| RB | Attention NN | 1142 | 4.2866 | 4.2520 | -0.0346 ± 0.0936 | -0.0166 ± 0.1711 | -0.1260 ± 0.1587 |
| RB | LightGBM | 1142 | 4.2382 | 4.1962 | -0.0420 ± 0.0229 | -0.0226 ± 0.0218 | -0.0823 ± 0.0045 |
| WR | Ridge | 1807 | 5.3008 | 5.0585 | -0.2423 ± 0.0000 | -0.0090 ± 0.0000 | -0.8517 ± 0.0000 |
| WR | NN | 1807 | 4.8995 | 4.8498 | -0.0497 ± 0.1821 | +0.0296 ± 0.1895 | -0.2943 ± 0.1588 |
| WR | Attention NN | 1807 | 4.7360 | 4.7684 | +0.0323 ± 0.0719 | +0.0697 ± 0.0299 | -0.0793 ± 0.3224 |
| WR | LightGBM | 1807 | 4.6915 | 4.6652 | -0.0264 ± 0.0266 | -0.0003 ± 0.0455 | -0.1181 ± 0.0261 |
| TE | Ridge | 968 | 3.6926 | 3.4456 | -0.2471 ± 0.0000 | -0.0588 ± 0.0000 | -0.7152 ± 0.0000 |
| TE | NN | 968 | 3.3150 | 3.2706 | -0.0444 ± 0.0113 | +0.0341 ± 0.0270 | -0.3456 ± 0.0222 |
| TE | Attention NN | 968 | 3.2506 | 3.1789 | -0.0717 ± 0.0283 | +0.0346 ± 0.0560 | -0.4647 ± 0.1052 |
| TE | LightGBM | 968 | 3.3313 | 3.3138 | -0.0175 ± 0.0261 | +0.0164 ± 0.0267 | -0.1535 ± 0.0235 |

##### 2025 low-participation rows

These test rows have encoded snap share below 50%, including missing rates encoded as zero. The subgroup describes outcomes retrospectively.

| Position | Model | Rows | Original MAE | Corrected MAE | Δ MAE ± SD | Δ RMSE ± SD | Δ signed bias ± SD |
|---|---|---:|---:|---:|---:|---:|---:|
| QB | Ridge | 143 | 4.3790 | 4.3870 | +0.0080 ± 0.0000 | +0.0067 ± 0.0000 | -0.0078 ± 0.0000 |
| QB | NN | 143 | 3.9629 | 3.8632 | -0.0997 ± 0.1501 | -0.0112 ± 0.0878 | -0.1625 ± 0.2343 |
| QB | Attention NN | 143 | 3.7452 | 3.7546 | +0.0094 ± 0.1504 | +0.0113 ± 0.1743 | +0.0065 ± 0.1354 |
| QB | LightGBM | 143 | 4.3998 | 4.4399 | +0.0400 ± 0.0694 | +0.0324 ± 0.0534 | +0.0667 ± 0.0760 |
| RB | Ridge | 1250 | 2.7682 | 2.7687 | +0.0004 ± 0.0000 | -0.0008 ± 0.0000 | -0.0051 ± 0.0000 |
| RB | NN | 1250 | 2.8780 | 2.8874 | +0.0093 ± 0.0333 | -0.0413 ± 0.0267 | +0.0705 ± 0.1384 |
| RB | Attention NN | 1250 | 2.8208 | 2.8043 | -0.0164 ± 0.0102 | -0.0199 ± 0.0298 | +0.0170 ± 0.1144 |
| RB | LightGBM | 1250 | 3.0579 | 3.0480 | -0.0098 ± 0.0129 | -0.0014 ± 0.0049 | -0.0205 ± 0.0164 |
| WR | Ridge | 1370 | 2.8722 | 2.8995 | +0.0272 ± 0.0000 | +0.0208 ± 0.0000 | +0.0425 ± 0.0000 |
| WR | NN | 1370 | 2.6037 | 2.5854 | -0.0183 ± 0.0592 | -0.0007 ± 0.0128 | -0.0085 ± 0.0929 |
| WR | Attention NN | 1370 | 2.4525 | 2.5159 | +0.0634 ± 0.0390 | +0.0735 ± 0.0469 | +0.0902 ± 0.0498 |
| WR | LightGBM | 1370 | 2.7714 | 2.7659 | -0.0055 ± 0.0076 | -0.0020 ± 0.0191 | -0.0090 ± 0.0107 |
| TE | Ridge | 944 | 1.7891 | 1.8131 | +0.0240 ± 0.0000 | +0.0080 ± 0.0000 | +0.0550 ± 0.0000 |
| TE | NN | 944 | 1.6914 | 1.6872 | -0.0042 ± 0.0119 | +0.0024 ± 0.0087 | +0.0031 ± 0.0055 |
| TE | Attention NN | 944 | 1.6938 | 1.6750 | -0.0188 ± 0.0357 | -0.0140 ± 0.0148 | -0.0286 ± 0.0996 |
| TE | LightGBM | 944 | 1.9742 | 1.9884 | +0.0142 ± 0.0123 | +0.0041 ± 0.0061 | +0.0243 ± 0.0218 |

##### 2025 higher-participation rows

These test rows have encoded snap share of at least 50%.

| Position | Model | Rows | Original MAE | Corrected MAE | Δ MAE ± SD | Δ RMSE ± SD | Δ signed bias ± SD |
|---|---|---:|---:|---:|---:|---:|---:|
| QB | Ridge | 544 | 6.0860 | 6.0864 | +0.0004 ± 0.0000 | -0.0013 ± 0.0000 | +0.0070 ± 0.0000 |
| QB | NN | 544 | 6.0914 | 6.1131 | +0.0217 ± 0.0291 | +0.0297 ± 0.0346 | +0.2044 ± 0.1675 |
| QB | Attention NN | 544 | 6.1781 | 6.1672 | -0.0108 ± 0.0067 | -0.0049 ± 0.0075 | +0.0679 ± 0.2819 |
| QB | LightGBM | 544 | 5.9889 | 5.9973 | +0.0084 ± 0.0284 | +0.0071 ± 0.0293 | -0.0062 ± 0.0663 |
| RB | Ridge | 509 | 6.9477 | 6.9376 | -0.0101 ± 0.0000 | -0.0013 ± 0.0000 | -0.0026 ± 0.0000 |
| RB | NN | 509 | 6.3454 | 6.3492 | +0.0039 ± 0.0192 | +0.0548 ± 0.0394 | -0.3165 ± 0.1526 |
| RB | Attention NN | 509 | 6.3289 | 6.3126 | -0.0164 ± 0.0670 | -0.0356 ± 0.1622 | +0.0178 ± 0.3598 |
| RB | LightGBM | 509 | 6.2608 | 6.2451 | -0.0157 ± 0.0553 | -0.0100 ± 0.0574 | +0.0333 ± 0.0315 |
| WR | Ridge | 1398 | 5.3372 | 5.3518 | +0.0146 ± 0.0000 | +0.0083 ± 0.0000 | +0.0705 ± 0.0000 |
| WR | NN | 1398 | 5.2616 | 5.2650 | +0.0034 ± 0.0280 | -0.0081 ± 0.0129 | +0.0613 ± 0.1011 |
| WR | Attention NN | 1398 | 5.2969 | 5.3202 | +0.0233 ± 0.0409 | -0.0035 ± 0.0098 | +0.2328 ± 0.3718 |
| WR | LightGBM | 1398 | 5.2589 | 5.2629 | +0.0041 ± 0.0023 | +0.0082 ± 0.0067 | +0.0279 ± 0.0459 |
| TE | Ridge | 716 | 4.2544 | 4.2546 | +0.0002 ± 0.0000 | -0.0073 ± 0.0000 | +0.0468 ± 0.0000 |
| TE | NN | 716 | 4.3502 | 4.3434 | -0.0068 ± 0.0044 | -0.0133 ± 0.0085 | +0.0118 ± 0.0367 |
| TE | Attention NN | 716 | 4.3386 | 4.3427 | +0.0041 ± 0.0510 | +0.0347 ± 0.0714 | -0.1289 ± 0.1638 |
| TE | LightGBM | 716 | 4.2314 | 4.2391 | +0.0077 ± 0.0094 | +0.0221 ± 0.0233 | -0.0031 ± 0.0389 |

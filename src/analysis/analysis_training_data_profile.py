"""Position-aware data profile of the QB/RB/WR/TE unified training splits.

Reads ``data/splits/{train,val,test}.parquet`` and produces a structured
markdown profile covering:

  1. Overview (shapes, grain, season/week coverage, position mix, dtypes)
  2. Column classification (engineered families, raw stats, targets, labels)
  3. Completeness by column and position
  4. Target distributions per position — min/pX/mean/max, zero%, skew, shape
  5. Fantasy-points label distribution and pairwise variant correlations
  6. Temporal drift (train, validation and test target means)
  7. Integrity checks (duplicate key rows, season_type, cross-split season overlap)
  8. Data-quality flags (empty columns, coverage changes, missing columns)
  9. Relationship summary (top fantasy-points correlates, high-|r| pairs)
 10. Recommended follow-ups based on observed coverage and correlations

Schema and integrity checks cover every input row. Target summaries and
relationships use only QB/RB/WR/TE. Null rates describe the source data
before imputation. The correlation matrix uses zero-filled numeric columns.

Outputs (``analysis_output/`` is gitignored):
  - ``analysis_output/training_data_profile.md``  (full markdown report)

Usage::

    python -m src.analysis.analysis_training_data_profile
"""

import os
import re

import numpy as np
import pandas as pd

from src.config import SPLITS_DIR

OUT_DIR = "analysis_output"
OUT_MD = os.path.join(OUT_DIR, "training_data_profile.md")

SKILL = ["QB", "RB", "WR", "TE"]
FANTASY_COLS = [
    "fantasy_points",
    "fantasy_points_ppr",
    "fantasy_points_half_ppr",
    "fantasy_points_standard",
]
FUMBLE_PARTS = ["sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]

# Per-position raw-stat targets (src/shared/position_data.py). fumbles_lost is DERIVED.
TARGETS = {
    "QB": [
        "passing_yards",
        "passing_tds",
        "interceptions",
        "rushing_yards",
        "rushing_tds",
        "fumbles_lost",
    ],
    "RB": [
        "rushing_yards",
        "rushing_tds",
        "receiving_yards",
        "receiving_tds",
        "receptions",
        "fumbles_lost",
    ],
    "WR": ["receiving_yards", "receiving_tds", "receptions", "fumbles_lost"],
    "TE": ["receiving_yards", "receiving_tds", "receptions", "fumbles_lost"],
}


def _add_fumbles_lost(df: pd.DataFrame) -> pd.DataFrame:
    parts = [c for c in FUMBLE_PARTS if c in df.columns]
    df = df.copy()
    df["fumbles_lost"] = sum(df[c].fillna(0) for c in parts) if parts else np.nan
    return df


def _classify(col: str) -> str:
    if col in {"season", "week"}:
        return "temporal"
    if col.endswith("_id") or col in {"player_name", "player_display_name", "headshot_url"}:
        return "identifier"
    if col in {"position", "position_group", "recent_team", "season_type", "opponent_team", "team"}:
        return "dimension"
    if col.startswith("fantasy_points"):
        return "fantasy label"
    for fam, pred in [
        ("rolling_*", lambda x: x.startswith("rolling_")),
        ("ewma_*", lambda x: x.startswith("ewma_")),
        ("trend_*", lambda x: x.startswith("trend_")),
        ("prior_season_*", lambda x: x.startswith("prior_season_")),
        ("opp_* (defense)", lambda x: x.startswith("opp_")),
        ("share", lambda x: "share" in x),
        (
            "weather/vegas",
            lambda x: bool(
                re.search(r"implied|dome|wind|temp|total_line|divisional|rest|grass|spread", x)
            ),
        ),
        (
            "epa/efficiency",
            lambda x: bool(re.search(r"epa|_rate$|_pct$|cpoe|pacr|dakota|racr|wopr", x)),
        ),
    ]:
        if pred(col):
            return fam
    if col.startswith("passing_") or col in ("completions", "attempts", "sacks", "sack_yards"):
        return "raw: passing"
    if col.startswith("rushing_") or col == "carries":
        return "raw: rushing"
    if col.startswith("receiving_") or col in ("receptions", "targets"):
        return "raw: receiving"
    if col.startswith("def_") or "fumble" in col or "tackle" in col:
        return "raw: defense/fumble"
    if re.search(r"fg_|pat_|^pat|kick|punt|return|gwfg", col):
        return "raw: kicking/return"
    return "raw: other"


def _dist_row(s: pd.Series) -> dict:
    s = s.dropna().astype(float)
    if len(s) == 0:
        return {}
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    zero = (s == 0).mean()
    neg = int((s < 0).sum())
    sk = s.skew()
    if zero > 0.6:
        shape = "zero-inflated"
    elif sk > 2:
        shape = "heavy right-skew"
    elif sk > 0.5:
        shape = "right-skew"
    elif sk < -0.5:
        shape = "left-skew"
    else:
        shape = "~symmetric"
    return dict(
        n=len(s),
        zero=zero,
        neg=neg,
        mn=s.min(),
        p5=q[0.05],
        p25=q[0.25],
        med=q[0.5],
        mean=s.mean(),
        p75=q[0.75],
        p95=q[0.95],
        p99=q[0.99],
        mx=s.max(),
        std=s.std(),
        skew=sk,
        shape=shape,
    )


def _dist_table(title: str, items: list, L: list) -> None:
    L.append(f"**{title}**\n")
    L.append(
        "| Stat | n | zero% | neg | min | p5 | p25 | med | mean | p75 | p95 | p99 | max | std | skew | shape |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for label, s in items:
        d = _dist_row(s)
        if not d:
            continue
        L.append(
            f"| {label} | {d['n']:,} | {d['zero']:.0%} | {d['neg']} | {d['mn']:.2f} | {d['p5']:.2f} | "
            f"{d['p25']:.2f} | {d['med']:.2f} | {d['mean']:.2f} | {d['p75']:.2f} | {d['p95']:.2f} | "
            f"{d['p99']:.2f} | {d['mx']:.2f} | {d['std']:.2f} | {d['skew']:.2f} | {d['shape']} |"
        )
    L.append("")


def build_profile() -> str:
    """Build and return the full markdown profile string."""
    splits = {
        name: pd.read_parquet(f"{SPLITS_DIR}/{name}.parquet") for name in ("train", "val", "test")
    }
    tr = splits["train"]
    orig_cols = tr.columns
    skill = {name: df[df["position"].isin(SKILL)] for name, df in splits.items()}
    skill_train = _add_fumbles_lost(skill["train"])

    L: list[str] = []

    L.append("# Training Data Profile — QB/RB/WR/TE unified splits\n")
    L.append(
        f"Read-only source: `{SPLITS_DIR}/{{train,val,test}}.parquet`. "
        "File-level checks include all positions. Targets, label means and correlations "
        "cover only QB/RB/WR/TE. `fumbles_lost` sums the available loss components.\n"
    )

    # 1. Overview
    L.append("## 1. Overview\n")
    L.append("| Split | Seasons | Rows | Cols | Mem (MB) | QB | RB | WR | TE | K |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, df in splits.items():
        pc = df["position"].value_counts().to_dict()
        sn = sorted(int(s) for s in df["season"].unique())
        srange = f"{sn[0]}–{sn[-1]}" if len(sn) > 1 else str(sn[0])
        mem = df.memory_usage(deep=True).sum() / 1e6
        L.append(
            f"| {name} | {srange} | {len(df):,} | {len(df.columns)} | {mem:.0f} | "
            f"{pc.get('QB', 0):,} | {pc.get('RB', 0):,} | {pc.get('WR', 0):,} | "
            f"{pc.get('TE', 0):,} | {pc.get('K', 0):,} |"
        )
    L.append("")
    dtype_str = ", ".join(f"{k}×{v}" for k, v in tr.dtypes.value_counts().items())
    L.append(
        "**Expected grain**: one row per `(player_id, season, week)`, REG-season only. "
        f"**Dtypes (train)**: {dtype_str}.\n"
    )

    # 2. Column classification
    L.append("## 2. Column classification (train)\n")
    buckets: dict[str, list[str]] = {}
    for c in orig_cols:
        buckets.setdefault(_classify(c), []).append(c)
    L.append("| Bucket | # cols | Examples |")
    L.append("|---|---:|---|")
    for b in sorted(buckets, key=lambda k: -len(buckets[k])):
        ex = ", ".join(f"`{c}`" for c in buckets[b][:5])
        L.append(f"| {b} | {len(buckets[b])} | {ex} |")
    L.append(f"\nTotal classified: {sum(len(v) for v in buckets.values())} / {len(orig_cols)}.\n")
    L.append(
        "**Targets per position** (raw stats; `fumbles_lost` derived): "
        + "; ".join(f"**{p}** → {', '.join(TARGETS[p])}" for p in SKILL)
        + ".\n"
    )

    # 3. Completeness
    L.append("## 3. Completeness (train)\n")
    # A missing column has no rate. A present, all-null column has rate 1.
    rates = pd.DataFrame({name: df.isna().mean() for name, df in splits.items()})
    nr = rates.loc[orig_cols, "train"]
    bands = [
        ("Complete (>99% non-null)", (nr < 0.01).sum()),
        ("Mostly complete (95–99%)", ((nr >= 0.01) & (nr < 0.05)).sum()),
        ("Incomplete (80–95%)", ((nr >= 0.05) & (nr < 0.20)).sum()),
        ("Sparse (<80% non-null)", (nr >= 0.20).sum()),
    ]
    L.append("| Band | # cols |")
    L.append("|---|---:|")
    for label, count in bands:
        L.append(f"| {label} | {int(count)} |")
    empty = sorted(nr[nr == 1.0].index)
    L.append(
        f"\n**Fully-empty columns ({len(empty)})** — 100% null in train: "
        + (", ".join(f"`{c}`" for c in empty) or "none")
        + ".\n"
    )
    sparse = nr[(nr >= 0.20) & (nr < 1.0)].sort_values(ascending=False)
    struct, genuine = [], []
    by_position = tr[sparse.index].isna().groupby(tr["position"], observed=True).mean()
    for c in sparse.index:
        home = by_position[c].idxmin()
        best = by_position.at[home, c]
        (struct if best < 0.05 else genuine).append((c, sparse[c], home, best))
    if struct:
        L.append(f"**Sparse overall ({len(struct)})** with <5% nulls in at least one position:\n")
        L.append("| Column | overall null% | home pos | null% in home |")
        L.append("|---|---:|---|---:|")
        for c, ov, home, hn in struct[:8]:
            L.append(f"| `{c}` | {ov:.0%} | {home} | {hn:.0%} |")
        L.append("")
    if genuine:
        L.append(f"**Sparse overall ({len(genuine)})** with ≥5% nulls in every position:\n")
        L.append("| Column | overall null% | best pos | null% in best pos |")
        L.append("|---|---:|---|---:|")
        for c, ov, home, hn in genuine[:12]:
            L.append(f"| `{c}` | {ov:.0%} | {home} | {hn:.0%} |")
        L.append("")

    # 4+5. Target distributions
    L.append("## 4. Target distributions (position-aware) + fantasy-point labels\n")
    _dist_table(
        "Fantasy points (all skill rows, train)",
        [(c, skill_train[c]) for c in FANTASY_COLS if c in skill_train.columns],
        L,
    )
    for p in SKILL:
        sub = skill_train[skill_train["position"] == p]
        _dist_table(
            f"{p} targets (within {p} rows, train)",
            [(t, sub[t]) for t in TARGETS[p] if t in sub.columns],
            L,
        )

    # 6. Temporal drift
    L.append("## 6. Temporal drift (QB/RB/WR/TE)\n")
    L.append("Mean of headline targets per split:")
    L.append("")
    L.append("| Metric | scope | train | val | test |")
    L.append("|---|---|---:|---:|---:|")
    drift_items = [
        ("fantasy_points", "all"),
        ("passing_yards", "QB"),
        ("rushing_yards", "RB"),
        ("receiving_yards", "WR"),
        ("receptions", "WR"),
    ]
    for m, scope in drift_items:
        vals = []
        for df in skill.values():
            rows = df if scope == "all" else df[df["position"] == scope]
            mean = rows[m].mean() if m in rows else None
            vals.append(f"{mean:.2f}" if pd.notna(mean) else "unavailable")
        L.append(f"| `{m}` | {scope} | " + " | ".join(vals) + " |")
    L.append("")
    missing = {name: rates.index.difference(df.columns) for name, df in splits.items()}
    common = rates.dropna()
    all_empty = common.index[common.eq(1).all(axis=1)]
    test_only = common.index[common[["train", "val"]].eq(1).all(axis=1) & common["test"].lt(1)]
    swing = common[common.max(axis=1) - common.min(axis=1) > 0.5]
    L.append("**Column availability across all positions**\n")
    for name, cols in missing.items():
        if len(cols):
            L.append(f"- Missing from {name} ({len(cols)}): " + ", ".join(f"`{c}`" for c in cols))
    L.append(f"- Shared columns: {len(common)}. All-null in every split: {len(all_empty)}.")
    L.append(f"- Shared columns with values only in test: {len(test_only)}.\n")
    if len(swing):
        L.append(
            f"**Availability drift ({len(swing)} cols)** — null rates differ by more than "
            "50 percentage points across splits.\n"
        )
        L.append("| Column | train null% | val null% | test null% |")
        L.append("|---|---:|---:|---:|")
        for c in swing.index[:15]:
            L.append(
                f"| `{c}` | {swing.loc[c, 'train']:.0%} | {swing.loc[c, 'val']:.0%} | {swing.loc[c, 'test']:.0%} |"
            )
        L.append("")

    # 7. Integrity
    L.append("## 7. Integrity & leakage checks\n")
    L.append("| Check | Value | Pass |")
    L.append("|---|---|:--:|")
    key = ["player_id", "season", "week"]
    seasons: dict[str, set] = {}
    for name, df in splits.items():
        dups = int(df.duplicated(subset=key).sum())
        L.append(
            f"| {name}: duplicate (player_id,season,week) | {dups} | {'✅' if dups == 0 else '❌'} |"
        )
        st = sorted(df["season_type"].unique().tolist())
        L.append(f"| {name}: season_type | {st} | {'✅' if st == ['REG'] else '❌'} |")
        seasons[name] = set(df["season"].unique())
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        ov = sorted(seasons[a] & seasons[b])
        L.append(f"| season overlap {a}∩{b} | {ov} | {'✅' if not ov else '❌'} |")
    L.append("")

    # 8. Quality flags
    L.append("## 8. Data-quality flags\n")
    L.append("| Severity | Finding |")
    L.append("|---|---|")
    followups = []
    if any(len(cols) for cols in missing.values()):
        L.append("| MED | Column names differ between splits. See §6 for missing columns. |")
        followups.append("Reconcile missing columns with the split builder and upstream schema.")
    if len(all_empty):
        L.append(
            "| MED | All-null across all splits: " + ", ".join(f"`{c}`" for c in all_empty) + " |"
        )
        followups.append(
            f"Check source coverage and consumers of the {len(all_empty)} all-null columns before removing them."
        )
    if len(test_only):
        L.append(
            "| MED | Observations only in test: " + ", ".join(f"`{c}`" for c in test_only) + " |"
        )
        followups.append(
            "Check training coverage before using columns with observations only in test."
        )
    if len(swing):
        L.append(
            f"| MED | {len(swing)} shared columns have a null-rate range above 50 percentage points. |"
        )
        followups.append(
            "Check the availability changes in §6 against source coverage and position mix."
        )
    if not followups:
        L.append(
            "| INFO | No missing columns, all-null columns across splits, test-only observations or large null-rate changes detected. |"
        )
    if "fantasy_points" in skill_train:
        fp_neg = int((skill_train["fantasy_points"] < 0).sum())
        L.append(f"| INFO | {fp_neg:,} QB/RB/WR/TE train rows have negative `fantasy_points`. |")
    if "snap_pct" in tr:
        sp0 = int((tr["snap_pct"] == 0).sum())
        L.append(f"| INFO | {sp0:,} train rows have zero `snap_pct`. |")
    L.append("")

    # 9. Relationships
    L.append("## 9. Relationships (QB/RB/WR/TE, train)\n")
    num = skill["train"].select_dtypes("number").fillna(0.0)
    num = num.loc[:, num.std() > 0]
    if "fantasy_points" in num:
        fp_corr = (
            num.corrwith(num["fantasy_points"])
            .drop(labels=FANTASY_COLS, errors="ignore")
            .pipe(lambda s: s.reindex(s.abs().sort_values(ascending=False).index))
        )
        L.append("**Top correlates of `fantasy_points`** (NaN→0):\n")
        L.append("| Feature | r |")
        L.append("|---|---:|")
        for c, r in fp_corr.head(10).items():
            L.append(f"| `{c}` | {r:.3f} |")
        L.append("")
    corr = num.corr().to_numpy()
    n_high_r = int(np.triu(np.abs(corr) > 0.95, k=1).sum())
    L.append(f"**{n_high_r} numeric pairs have |r|>0.95** after zero filling.\n")
    fp_vars = [c for c in FANTASY_COLS if c in num]
    if len(fp_vars) > 1:
        L.append(
            "Fantasy-point correlations after zero filling: "
            + ", ".join(
                f"`{fp_vars[0]}`~`{c}` r={num[fp_vars[0]].corr(num[c]):.4f}" for c in fp_vars[1:]
            )
            + ".\n"
        )

    # 10. Follow-ups
    L.append("## 10. Recommended follow-ups\n")
    if n_high_r:
        followups.append(
            f"Review the {n_high_r} highly correlated pairs using "
            "`python -m src.analysis.analysis_feature_audit QB RB WR TE`."
        )
    L.extend(f"{i}. {item}" for i, item in enumerate(followups, 1))
    if not followups:
        L.append("No follow-ups triggered by the column coverage and correlation checks.")
    L.append("")

    return "\n".join(L)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    report = build_profile()
    with open(OUT_MD, "w") as fh:
        fh.write(report + "\n")
    print(report)
    print(f"\nReport written: {OUT_MD}")


if __name__ == "__main__":
    main()

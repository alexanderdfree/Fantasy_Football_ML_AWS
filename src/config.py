import os

# === Historical data and evaluation calendar ===
# SEASONS governs the immutable data release. Live ingestion uses this boundary
# to distinguish an archived year from the current season.
CONTEXT_SEASON = 2012
K_FIRST_SEASON = 2015  # post-PAT-rule era
DEVELOPMENT_SEASONS = [2022, 2023]
CONFIRMATION_SEASONS = [2024, 2025]  # retrospective, previously seen by developers
PROSPECTIVE_START_SEASON = 2026  # only timestamped pregame forecasts qualify
PROSPECTIVE_FULL_SEASON = 2027
SEASONS = list(range(CONTEXT_SEASON, CONFIRMATION_SEASONS[-1] + 1))
POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]
MIN_GAMES_PER_SEASON = 6
# Raw nflverse cache dir. FF_CACHE_DIR overrides (the usual env-var-override
# shape, cf. FF_DEVICE): the test suite redirects it to a per-session temp
# dir (root conftest.py) so loader runs inside tests never write the real
# cache. Unset in production — the default is unchanged.
CACHE_DIR = os.environ.get("FF_CACHE_DIR", "data/raw")
SPLITS_DIR = "data/splits"

# === Scoring ===
# Base scoring (shared across all formats)
_BASE_SCORING = {
    "passing_yards": 0.04,
    "passing_tds": 4,
    "interceptions": -2,
    "rushing_yards": 0.1,
    "rushing_tds": 6,
    "receiving_yards": 0.1,
    "receiving_tds": 6,
    "fumbles_lost": -2,
}

# Full scoring dicts per format
# (reception weight per format lives in each SCORING_* dict's "receptions" key —
# 0.0 / 0.5 / 1.0 — which is what predictions_to_fantasy_points consumes.)
SCORING_STANDARD = {**_BASE_SCORING, "receptions": 0.0}
SCORING_HALF_PPR = {**_BASE_SCORING, "receptions": 0.5}
SCORING_PPR = {**_BASE_SCORING, "receptions": 1.0}

# Default (full PPR) — backwards compatible
SCORING = SCORING_PPR

# === Legacy single split for regression checks ===
TEST_SEASONS = [CONFIRMATION_SEASONS[-1]]
VAL_SEASONS = [TEST_SEASONS[0] - 1]
TRAIN_SEASONS = list(range(CONTEXT_SEASON + 1, VAL_SEASONS[0]))

# === Cross-Validation (expanding window) ===
CV_VAL_SEASONS = [s - 1 for s in DEVELOPMENT_SEASONS + CONFIRMATION_SEASONS]

# === Rolling-origin (walk-forward) multi-season TEST evaluation ===
# Each scoring season T follows fit through T−2 and validation on T−1.
# The final expanding origin matches the standard single-split calendar.
ROLLING_ORIGIN_TEST_SEASONS = DEVELOPMENT_SEASONS + CONFIRMATION_SEASONS

# === Features: Rolling ===
ROLLING_WINDOWS = [3, 5, 8]
ROLL_STATS = [
    "fantasy_points",
    "targets",
    "receptions",
    "carries",
    "rushing_yards",
    "receiving_yards",
    "passing_yards",
    "attempts",
    "snap_pct",
]
ROLL_AGGS = ["mean", "std", "max"]

# === Features: EWMA ===
EWMA_STATS = [
    "fantasy_points",
    "targets",
    "carries",
    "receiving_yards",
    "rushing_yards",
    "passing_yards",
    "snap_pct",
]
EWMA_SPANS = [3, 5]

# === Features: Trend/Momentum ===
TREND_STATS = ["fantasy_points", "targets", "carries", "snap_pct"]

# === Features: Share ===
SHARE_WINDOWS = [3, 5]

# === Features: Opponent/Matchup ===
OPP_ROLLING_WINDOW = 5

# === Ridge ===
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]

# === Neural Net ===
NN_HIDDEN_LAYERS = [128, 64, 32]
NN_DROPOUT = 0.3
NN_LR = 1e-3
NN_WEIGHT_DECAY = 1e-4
NN_EPOCHS = 200
NN_BATCH_SIZE = 256
NN_PATIENCE = 15

# === LR Scheduler ===
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5

# === Backtest ===
TOP_K_RANKING = 12

# === Paths ===
FIGURES_DIR = "outputs/figures"
MODELS_DIR = "outputs/models"

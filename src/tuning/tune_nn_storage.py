"""Storage names for the current ``tune_nn`` Optuna search space.

This module is intentionally dependency-free so Batch aggregation utilities can
share the same S3/local naming contract without importing ``src.tuning.tune_nn``
and pulling in Optuna.
"""

from src.tuning.search_protocol import DEFAULT_ORIGIN, study_protocol, study_version

# Optuna scores are in ``OBJECTIVE_METRIC`` units: every trial optimizes
# validation PPR fantasy-point RMSE, so both scope roots carry the
# ``_fp_rmse_ppr_v1`` objective suffix and never resume a combined-loss study
# or count Torch 2.14 trials toward the Torch 2.16 budget. The v4 roots
# keep the v3 search spaces and objective. Existing v3 studies stay available
# to explicit versioned lookups.
OBJECTIVE_METRIC = "fantasy_rmse_ppr"
SEARCH_SPACE_VERSION = "scheduler_v4_fp_rmse_ppr_v1"

# Shared metadata stays importable on orchestration runners without torch.
ENSEMBLE_POSITIONS = ("QB", "RB", "WR", "TE")
DEFAULT_STACKED_SEEDS = 24
DEFAULT_CUDA_GRAPH = True
DEFAULT_CUDA_GRAPH_FULL = True
DEFAULT_PARALLEL_BACKEND = "auto"


def stacked_default_seed_list(n: int = DEFAULT_STACKED_SEEDS) -> list[int]:
    """The canonical ensemble seeds, available without importing the trainer."""
    return list(range(42, 42 + n))


# Root namespace for the attention game-history-branch tuner (``tune_nn
# --scope history``). The v2 isolation still searches ONLY attn_max_seq_len + the
# per-game token bundles and freezes the entire production recipe (sizing, lr,
# batch, scheduler, static backbone), so its trials must NOT mix with the
# default full study OR the v1 history studies (Optuna rejects a
# param-space mismatch in one study; v1 also co-sampled lr/sizing, which
# confounded its objective — GH #1239). The graph/mps/full suffixing below
# applies to this root too. v4 is a fresh namespace for the same isolated
# parameter space; the objective suffix mirrors SEARCH_SPACE_VERSION.
HISTORY_SEARCH_SPACE_VERSION = "history_v4_fp_rmse_ppr_v1"

# Search-space roots selectable by ``--scope``. ``resolve_search_space_version``
# applies the execution-profile (mps/graph/full) suffixes to whichever root.
SCOPE_ROOTS: dict[str, str] = {
    "full": SEARCH_SPACE_VERSION,
    "history": HISTORY_SEARCH_SPACE_VERSION,
}


# The corrected hurdle mean changes validation PPR RMSE for reception heads.
# Keep the v3 and v4 studies addressable and preserve the identities of positions
# without that head. Batch launch and collection must stay torch-free.
_RECEPTION_ROOTS = {
    "full": "scheduler_v5_fp_rmse_ppr_v1",
    "history": "history_v5_fp_rmse_ppr_v1",
}


def study_root(pos: str, scope: str = "full") -> str:
    roots = _RECEPTION_ROOTS if pos.upper() in ("RB", "WR", "TE") else SCOPE_ROOTS
    return roots[scope]


def resolve_search_space_version(
    parallel_backend: str = "thread",
    *,
    cuda_graph: bool = False,
    full_graph: bool = False,
    root: str = SEARCH_SPACE_VERSION,
) -> str:
    """Storage namespace for the execution profile.

    ``root`` selects the position-specific model recipe, search space and objective.
    The mps/graph/full suffixes below are applied to it. CUDA-graph/MPS tuning follows a different
    training trajectory from the eager local default. Keep those studies separate so
    Batch graph-enabled results never resume from an older eager study DB.

    The thread backend honors ``cuda_graph`` too: since the 2026-06-05
    autodetect-ON cutover, sm_80+ boxes run graphed by default, so a
    thread-backend tune on such a box must not resume (or pollute) the eager
    study — graphed runs compare to graphed runs (ADR-0017).

    ``cuda_graph`` must be the trainer's *actual* capture decision —
    ``src.shared.utils.cuda_graph_enabled()`` on the box that trains, or, for
    the Batch launcher's submit-side prediction, the CLI bool it also injects
    as ``FF_CUDA_GRAPH`` — never a raw env-truthy read. Post-cutover the env is
    a force-OFF override only: an sm_80+ box with it unset trains graphed, and
    a sub-sm_80 box with ``FF_CUDA_GRAPH=1`` trains eager.

    ``full_graph`` (FF_CUDA_GRAPH_FULL: gather+forward+loss in one capture)
    appends ``full`` to the graph namespaces — yet another trajectory regime,
    same separation rationale, same resolved-decision rule (the trainer's
    ``cuda_graph_full_enabled()``, or the launcher's submit-side CLI bool). It
    composes only WITH ``cuda_graph`` (the trainer's full-step gate requires
    the base gate), so full-without-graph resolves to the plain namespace
    rather than inventing an unreachable one.
    """
    if parallel_backend == "mps":
        base = f"{root}_mps_graph" if cuda_graph else f"{root}_mps"
    else:
        base = f"{root}_graph" if cuda_graph else root
    if full_graph and cuda_graph:
        return f"{base}full"
    return base


def s3_prefix(version: str = SEARCH_SPACE_VERSION) -> str:
    return f"tune_nn/{version}"


def resolve_batch_storage_versions(
    positions,
    *,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    cuda_graph: bool = DEFAULT_CUDA_GRAPH,
    cuda_graph_full: bool = DEFAULT_CUDA_GRAPH_FULL,
    stacked_seeds: int | None = None,
    stacked_epochs: int = 30,
    scope: str = "full",
    origin: int = DEFAULT_ORIGIN,
    release: str | None = None,
    seed: int = 42,
) -> dict[str, str]:
    """Resolve launch_tune namespaces, including eager K/DST fallback jobs."""
    width = DEFAULT_STACKED_SEEDS if stacked_seeds is None else stacked_seeds
    backend = "mps" if parallel_backend == "auto" else parallel_backend
    versions = {}
    for pos in positions:
        pos_width = width if pos.upper() in ENSEMBLE_POSITIONS else 0
        stacked = pos_width >= 2
        version = resolve_search_space_version(
            backend,
            cuda_graph=cuda_graph and not stacked,
            full_graph=cuda_graph_full and not stacked,
            root=study_root(pos, scope),
        )
        profile = version + (f"_ens{pos_width}x{stacked_epochs}" if stacked else "")
        if release:
            protocol = nn_protocol(origin, release, seed, pos_width)
            profile = study_version(profile, protocol)
        versions[pos] = profile
    return versions


def nn_protocol(origin, release, seed, width):
    return study_protocol(origin, release, folds=1, seeds=range(seed, seed + max(1, width)))


def verify_search_result(entry, *, position, origin, release=None, version=None):
    """Check the persisted protocol against the request and its storage identity."""
    from src.orchestration.datasets import require_id

    protocol = entry.get("search_protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Missing development search protocol")
    dataset = require_id(protocol.get("dataset_id"), "tuning release")
    if release and release != dataset:
        raise ValueError("Unexpected tuning data release")
    seeds = protocol.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(type(s) is int for s in seeds):
        raise ValueError("Invalid tuning seeds")
    if protocol != nn_protocol(origin, dataset, seeds[0], len(seeds)):
        raise ValueError(f"Expected the development search protocol for origin {origin}")
    stored = entry.get("storage_version", "")
    profile = stored.rpartition("_dev")[0]
    if not profile or stored != study_version(profile, protocol) or (version and version != stored):
        raise ValueError("Unexpected development storage version")
    # Run-ID and local collection have no requested profile to compare against.
    # An explicit version may still select a historical development study.
    if version is None and not any(
        profile == root or profile.startswith(f"{root}_")
        for root in (study_root(position, scope) for scope in SCOPE_ROOTS)
    ):
        raise ValueError(f"Unexpected development study root for {position}")
    if entry.get("objective_metric") != OBJECTIVE_METRIC or entry.get("scoring_format") != "ppr":
        raise ValueError("Unexpected tuning objective or scoring format")
    return dataset


def study_name(pos: str, version: str | None = None) -> str:
    if version is None:
        version = study_root(pos)
    return f"nn_{version}_{pos.lower()}"


def study_db_path(pos: str, version: str | None = None) -> str:
    if version is None:
        version = study_root(pos)
    return f"tune_nn_{version}_{pos.lower()}.db"


def s3_key_prefix(pos: str, version: str | None = None) -> str:
    if version is None:
        version = study_root(pos)
    return f"{s3_prefix(version)}/{pos.lower()}"

"""Run the TE holdout or expanding-window pipeline."""

from functools import partial

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.shared import run_pipeline_factory
from src.shared.position_pipeline import build_pipeline_config
from src.te.config import POSITION_CONFIG

CONFIG = build_pipeline_config("TE", POSITION_CONFIG)
run = partial(run_pipeline_factory.run, "TE")
run_cv = partial(run_pipeline_factory.run_cv, "TE")

if __name__ == "__main__":
    run_pipeline_factory.cli_main("TE", run, run_cv)

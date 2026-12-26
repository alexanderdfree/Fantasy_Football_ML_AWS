"""Run the RB holdout or expanding-window pipeline."""

from functools import partial

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rb.config import POSITION_CONFIG
from src.shared import run_pipeline_factory
from src.shared.position_pipeline import build_pipeline_config

CONFIG = build_pipeline_config("RB", POSITION_CONFIG)
run = partial(run_pipeline_factory.run, "RB")
run_cv = partial(run_pipeline_factory.run_cv, "RB")

if __name__ == "__main__":
    run_pipeline_factory.cli_main("RB", run, run_cv)

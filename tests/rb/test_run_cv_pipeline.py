"""Exercise RB cross-validation and its final holdout on real splits."""

import pytest

from src.shared.run_pipeline_factory import build_tiny_config
from tests.shared.position_fixtures import check_cross_validation, real_cv_splits


@pytest.mark.e2e
@pytest.mark.timeout(180)
def test_rb_cross_validation(tmp_path):
    cfg = build_tiny_config("RB")
    check_cross_validation("RB", cfg, real_cv_splits("RB"), tmp_path)

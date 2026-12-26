"""Exercise WR cross-validation and its final holdout on real splits."""

import pytest

from tests.shared.position_fixtures import check_cross_validation, real_cv_splits
from tests.wr.conftest import standalone_tiny_config


@pytest.mark.e2e
@pytest.mark.timeout(180)
def test_wr_cross_validation(tmp_path):
    cfg = standalone_tiny_config()
    check_cross_validation("WR", cfg, real_cv_splits("WR"), tmp_path)

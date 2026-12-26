import subprocess
import sys

import pytest

from src.tuning.aggregate_scheduler import _md_table


@pytest.mark.unit
def test_scheduler_markdown_table_has_matching_column_counts():
    table = _md_table(
        [
            {
                "position": "QB",
                "production_type": "onecycle",
                "aggregated": {},
                "verdict": {},
                "sentinel_ok": True,
            }
        ]
    )
    header, delimiter, row = table.splitlines()[:3]

    def columns(line):
        return len(line.strip("|").split("|"))

    assert columns(header) == columns(delimiter) == columns(row) == 9


@pytest.mark.unit
def test_scheduler_markdown_labels_each_position_with_its_decision_metric():
    old = {
        "position": "QB",
        "production_type": "onecycle",
        "aggregated": {"onecycle": {"attn_fp_mae_mean": 4.0, "attn_fp_mae_std": 0.1}},
        "verdict": {"winner": "onecycle"},
        "sentinel_ok": True,
    }
    current = {
        **old,
        "position": "RB",
        "primary_metric": "rmse",
        "aggregated": {
            "onecycle": {
                "attn_fp_rmse_mean": 5.2,
                "attn_fp_rmse_std": 0.3,
                "attn_fp_mae_mean": 3.9,
                "attn_fp_mae_std": 0.2,
            }
        },
    }
    table = _md_table([old, current])
    assert "| QB | 1cycle | MAE | 4.0000±0.1000*" in table
    assert "| RB | 1cycle | RMSE | 5.2000±0.3000*" in table


@pytest.mark.unit
def test_scheduler_report_cli_needs_no_training_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import runpy, sys; sys.modules['boto3'] = object(); "
            "sys.argv = ['aggregate_scheduler', '--help']; "
            "runpy.run_module('src.tuning.aggregate_scheduler', run_name='__main__')",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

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

    assert columns(header) == columns(delimiter) == columns(row) == 8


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

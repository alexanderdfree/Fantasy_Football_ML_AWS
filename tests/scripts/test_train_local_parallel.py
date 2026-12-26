"""Local training should only enable History sync for an explicit model bucket."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("bucket", [None, "history-bucket"])
def test_wrapper_requires_explicit_history_bucket(tmp_path: Path, bucket: str | None) -> None:
    # Stand in for the training runner. Report only the forwarded settings.
    runner = tmp_path / "python"
    runner.write_text(
        '#!/usr/bin/env bash\nprintf "%s/%s\\n" "${FF_MODEL_S3_BUCKET:-}" "$FF_MODEL_S3_PREFIX"\n',
        encoding="utf-8",
    )
    runner.chmod(0o755)
    env = {
        "HOME": str(tmp_path),
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "S3_BUCKET": "training-bucket",
        "FF_MEMORY_S3_BUCKET": "memory-bucket",
    }
    if bucket:
        env["FF_MODEL_S3_BUCKET"] = bucket
    result = subprocess.run(
        ["bash", "scripts/train-local-parallel.sh"],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == f"{bucket or ''}/models"
    assert ("WARNING: no AWS creds" in result.stderr) == bool(bucket)

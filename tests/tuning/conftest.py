"""Synthetic settings for mocked remote launchers."""

import pytest


@pytest.fixture
def launch_bucket(monkeypatch):
    monkeypatch.setenv("FF_S3_BUCKET", "test-bucket")

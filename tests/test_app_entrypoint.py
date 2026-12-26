"""The dev entrypoint must compose the same routes and state as the imported app.

Previously routes registered on a different module's app and ``python -m``
served only 404s. The blueprint factory now supports distinct complete Flask
instances; assert actual route behavior and explicit state ownership.
"""

from __future__ import annotations

import runpy
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from src.artifacts.snapshot_state import DEFAULT_STATE

pytestmark = pytest.mark.unit


def test_main_entrypoint_serves_complete_composed_app(monkeypatch):
    """The ``__main__`` branch must serve the complete composed application.

    ``runpy.run_module(..., run_name="__main__")`` mirrors ``python -m``: it
    executes app.py's code in a fresh ``__main__`` namespace (creating the
    throwaway duplicate Flask app) without touching sys.modules. ``Flask.run``
    is patched so no server binds; we only capture which instance the branch
    would serve.
    """
    import flask

    import src.serving.app as app_module

    # This exercises a cold application entrypoint, independently of a prior
    # serving test's deliberately degraded default-owner cache.
    monkeypatch.setattr(DEFAULT_STATE, "cache", {})

    captured = {}

    def fake_run(self, *args, **kwargs):
        captured["app"] = self

    monkeypatch.setattr(flask.Flask, "run", fake_run)

    # ``run_module`` re-executes app.py as ``__main__`` while the canonical
    # ``src.serving.app`` is already imported (by sibling serving tests, or by
    # the __main__ branch's own ``from src.serving.app import app``). runpy's
    # ``_get_module_details`` then emits a generic "<mod> found in sys.modules
    # ... prior to execution ... may result in unpredictable behaviour"
    # RuntimeWarning. That *is* the double-module scenario this test asserts we
    # handle correctly, so the warning is expected here — suppress just that
    # message to keep the CI warnings summary clean (any other RuntimeWarning
    # still surfaces).
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*found in sys\.modules.*prior to execution.*",
            category=RuntimeWarning,
        )
        runpy.run_module("src.serving.app", run_name="__main__")

    served = captured["app"]
    rules = {(rule.rule, tuple(sorted(rule.methods))) for rule in served.url_map.iter_rules()}
    expected = {
        (rule.rule, tuple(sorted(rule.methods))) for rule in app_module.app.url_map.iter_rules()
    }
    assert rules == expected
    assert len(rules) > 10
    assert served.extensions["ffp_state"] is DEFAULT_STATE
    with served.test_client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.is_json


def test_direct_script_can_boot_without_an_installed_project(tmp_path):
    script = Path(__file__).resolve().parents[1] / "src/serving/app.py"
    # An isolated interpreter keeps this checkout off sys.path until the script runs.
    code = """
import os, runpy, sys
from flask import Flask

os.environ["FF_ALLOW_RUNTIME_INFERENCE"] = "0"
apps = []
Flask.run = lambda app, **kwargs: apps.append(app)
runpy.run_path(sys.argv[1], run_name="__main__")
assert apps[0].test_client().get("/health").status_code == 200
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(script)], cwd=tmp_path, check=True)

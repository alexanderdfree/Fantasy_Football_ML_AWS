"""Unit tests for the sustained AI quota-exhaustion detector."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.maintenance import check_ai_quota_limit as quota

pytestmark = pytest.mark.unit


def test_claude_weekly_limit_detected_and_five_hour_ignored():
    weekly_event = [
        {
            "type": "rate_limit_event",
            "rate_limit_info": {
                "unifiedWindows": {
                    "seven_day": {
                        "status": "rejected",
                        "resetsAt": "2027-01-05T00:00:00Z",
                    }
                }
            },
        }
    ]
    reason, resets_at = quota.inspect_claude_messages(weekly_event, now_epoch=1_700_000_000.0)
    assert reason == "rate_limit_event.unifiedWindows.seven_day=rejected"
    assert resets_at == "2027-01-05T00:00:00Z"

    five_hour_event = [
        {
            "type": "rate_limit_event",
            "rate_limit_info": {
                "status": "rejected",
                "rateLimitType": "five_hour",
                "resetsAt": 1_700_003_600,
            },
        },
        {
            "type": "result",
            "is_error": True,
            "result": "You've hit your 5-hour session limit; resets in 2 hours",
        },
    ]
    assert quota.inspect_claude_messages(five_hour_event, now_epoch=1_700_000_000.0) == ("", "")


def test_gemini_sustained_quota_vs_transient_rpm():
    transient = "ERROR 429 RESOURCE_EXHAUSTED: requests per minute rate_limit_exceeded\n"
    assert quota.inspect_gemini_log(transient) == ("", "")

    sustained = (
        "2026-12-26T12:00:00Z ERROR RESOURCE_EXHAUSTED: daily quota exhausted; "
        "resets 2026-12-27T00:00:00Z\n"
    )
    reason, resets_at = quota.inspect_gemini_log(sustained)
    assert reason == "gemini_quota=sustained_resource_exhausted"
    assert resets_at == "2026-12-26T12:00:00Z"


def test_main_outputs_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "github_output.txt"
    telemetry = tmp_path / "telemetry.log"
    telemetry.write_text("daily quota limit exceeded\n", encoding="utf-8")

    monkeypatch.delenv("EXECUTION_FILE", raising=False)
    monkeypatch.delenv("DEFAULT_EXECUTION_FILE", raising=False)
    monkeypatch.delenv("STEP_LOG_FILE", raising=False)
    monkeypatch.setenv("GEMINI_TELEMETRY_FILE", str(telemetry))
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("STEP_OUTCOME", "failure")
    assert quota.main() == 0
    assert "quota_limit_reached=true" in out.read_text(encoding="utf-8")

    # Non-quota failure exits 1 so CI fails loudly.
    out.write_text("", encoding="utf-8")
    telemetry.write_text("SyntaxError: unexpected token\n", encoding="utf-8")
    assert quota.main() == 1
    assert "quota_limit_reached=false" in out.read_text(encoding="utf-8")

    # Claude JSON execution file happy path.
    exec_file = tmp_path / "exec.json"
    exec_file.write_text(
        json.dumps(
            [
                {
                    "type": "result",
                    "is_error": True,
                    "result": "You've reached your weekly usage limit; resets Monday",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("EXECUTION_FILE", str(exec_file))
    out.write_text("", encoding="utf-8")
    assert quota.main() == 0
    assert "quota_limit_reached=true" in out.read_text(encoding="utf-8")

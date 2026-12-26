#!/usr/bin/env python3
"""Detect sustained/weekly AI usage quota exhaustion from Gemini or Claude CI logs.

Distinguishes terminal billing/daily/weekly quota exhaustion (which should cleanly
auto-disable the review workflow until reset) from transient per-minute 429s or
5-hour session limits (which should keep the workflow active).

Reads ``STEP_OUTCOME``, ``GITHUB_OUTPUT``, optional ``EXECUTION_FILE`` /
``DEFAULT_EXECUTION_FILE`` (Claude JSON), ``GEMINI_TELEMETRY_FILE`` /
``STEP_LOG_FILE`` (Gemini CLI logs), and optional ``AI_QUOTA_NOW_EPOCH``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

CLAUDE_USAGE_PREFIXES = (
    "you've hit your",
    "you've reached your",
    "you're out of extra usage",
    "you're out of usage credits",
)
SAME_DAY_RESET_RE = re.compile(
    r"^\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|^in\s+\d+\s*(?:s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b",
    re.IGNORECASE,
)
GEMINI_TRANSIENT_RE = re.compile(
    r"per[- ]minute|requests per minute|rpm|tokens per minute|tpm|rate_limit_exceeded|five[- ]hour|5[- ]hour",
    re.IGNORECASE,
)
GEMINI_SUSTAINED_QUOTA_RE = re.compile(
    r"resource_exhausted.*(?:daily|weekly|quota|billing|credits|limit)|"
    r"(?:daily|weekly|monthly)\s+(?:quota|usage)\s+(?:limit|exhausted|exceeded)|"
    r"billing\s+account.*(?:disabled|exhausted|quota)|"
    r"out of (?:extra usage|usage credits|quota)",
    re.IGNORECASE,
)


def _epoch_seconds(raw: object) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and raw > 0:
        return raw / 1000.0 if raw > 10_000_000_000 else float(raw)
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.isdigit():
            number = int(text)
            return number / 1000.0 if number > 10_000_000_000 else float(number)
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    return None


def _format_reset_time(raw: object) -> str:
    timestamp = _epoch_seconds(raw)
    if timestamp is not None:
        return datetime.fromtimestamp(timestamp, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return ""


def _text_indicates_claude_weekly_limit(text: str) -> bool:
    normalized = " ".join(text.strip().split())
    lowered = normalized.lower()
    if not any(lowered.startswith(prefix) for prefix in CLAUDE_USAGE_PREFIXES):
        return False
    if any(
        token in lowered
        for token in ("5-hour", "five-hour", "5 hour", "five hour", "session limit")
    ):
        return False
    if any(token in lowered for token in ("weekly", "7-day", "seven-day", "seven_day")):
        return True
    match = re.search(r"\bresets\s+(.+)$", normalized, re.IGNORECASE)
    if not match:
        return False
    return not bool(SAME_DAY_RESET_RE.match(match.group(1).strip()))


def inspect_claude_messages(messages: list[object], *, now_epoch: float) -> tuple[str, str]:
    """Return ``(reason, resets_at)`` when Claude hit a weekly/7-day usage limit."""
    reason = ""
    resets_at = ""
    saw_five_hour = False
    error_texts: list[str] = []

    for item in messages:
        if not isinstance(item, dict):
            continue
        msg_type = item.get("type")
        if msg_type == "rate_limit_event":
            info = item.get("rate_limit_info")
            if not isinstance(info, dict):
                continue
            unified = info.get("unifiedWindows")
            if isinstance(unified, dict):
                for key, window in unified.items():
                    if not isinstance(window, dict) or window.get("status") != "rejected":
                        continue
                    window_name = str(key)
                    if window_name.startswith(("seven_day", "weekly")) and not reason:
                        reason = f"rate_limit_event.unifiedWindows.{window_name}=rejected"
                        resets_at = resets_at or _format_reset_time(
                            window.get("resetsAt") or window.get("resets_at")
                        )
                    elif window_name == "five_hour":
                        saw_five_hour = True
            if info.get("status") == "rejected":
                limit_type = str(info.get("rateLimitType") or "")
                if limit_type.startswith(("seven_day", "weekly")):
                    if not reason:
                        reason = f"rate_limit_event.{limit_type}=rejected"
                    resets_at = resets_at or _format_reset_time(
                        info.get("resetsAt") or info.get("overageResetsAt")
                    )
                elif limit_type == "five_hour":
                    saw_five_hour = True
                else:
                    reset_ts = _epoch_seconds(info.get("resetsAt"))
                    if reset_ts is not None and (reset_ts - now_epoch) > 5.5 * 3600:
                        if not reason:
                            reason = f"rate_limit_event.{limit_type or 'rejected'}=resets_gt_5h"
                        resets_at = resets_at or _format_reset_time(info.get("resetsAt"))
        elif msg_type == "system" and item.get("subtype") == "api_retry":
            usage_limit = item.get("usage_limit")
            if isinstance(usage_limit, dict):
                limit_type = str(usage_limit.get("rate_limit_type") or "")
                if limit_type.startswith(("seven_day", "weekly")):
                    if not reason:
                        reason = f"api_retry.{limit_type}"
                    resets_at = resets_at or _format_reset_time(
                        usage_limit.get("resets_at") or usage_limit.get("resetsAt")
                    )
                elif limit_type == "five_hour":
                    saw_five_hour = True
        elif msg_type == "assistant" and item.get("error") in ("rate_limit", "billing_error"):
            content = (item.get("message") or {}).get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        error_texts.append(block["text"])
        elif msg_type == "result" and item.get("is_error") is True:
            if isinstance(item.get("result"), str):
                error_texts.append(item["result"])
            errors = item.get("errors")
            if isinstance(errors, list):
                error_texts.extend(e for e in errors if isinstance(e, str))

    if not reason and not saw_five_hour:
        for text in error_texts:
            if _text_indicates_claude_weekly_limit(text):
                reason = "error_message=weekly_usage_limit"
                break
    return reason, resets_at


def inspect_gemini_log(text: str) -> tuple[str, str]:
    """Return ``(reason, resets_at)`` when Gemini CLI telemetry/logs hit sustained quota."""
    reason = ""
    resets_at = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if GEMINI_TRANSIENT_RE.search(line):
            continue
        if GEMINI_SUSTAINED_QUOTA_RE.search(line):
            reason = "gemini_quota=sustained_resource_exhausted"
            match = re.search(r"20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", line)
            if match:
                resets_at = match.group(0)
            break
    return reason, resets_at


def main() -> int:
    now_epoch = float(os.environ.get("AI_QUOTA_NOW_EPOCH") or time.time())
    reason = ""
    resets_at = ""

    exec_path_str = (
        os.environ.get("EXECUTION_FILE") or os.environ.get("DEFAULT_EXECUTION_FILE") or ""
    )
    if exec_path_str:
        exec_path = Path(exec_path_str)
        if exec_path.is_file():
            try:
                loaded = json.loads(exec_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    reason, resets_at = inspect_claude_messages(loaded, now_epoch=now_epoch)
            except (OSError, json.JSONDecodeError):
                pass

    if not reason:
        for env_key in ("GEMINI_TELEMETRY_FILE", "STEP_LOG_FILE"):
            candidate = os.environ.get(env_key, "").strip()
            if not candidate:
                continue
            path = Path(candidate)
            if path.is_file():
                try:
                    reason, resets_at = inspect_gemini_log(
                        path.read_text(encoding="utf-8", errors="replace")
                    )
                except OSError:
                    continue
                if reason:
                    break

    reached = bool(reason)
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with Path(github_output).open("a", encoding="utf-8") as handle:
            handle.write(f"quota_limit_reached={'true' if reached else 'false'}\n")
            handle.write(f"weekly_limit_reached={'true' if reached else 'false'}\n")
            handle.write(f"resets_at={resets_at}\n")

    outcome = os.environ.get("STEP_OUTCOME", "")
    if reached:
        detail = f" (resets at {resets_at})" if resets_at else ""
        print(
            f"::warning::Sustained AI quota limit reached ({reason}){detail}; "
            "disabling automated review workflows."
        )
        return 0

    if outcome not in ("success", "skipped", ""):
        print(
            "::error::AI review step failed without hitting a sustained quota limit.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

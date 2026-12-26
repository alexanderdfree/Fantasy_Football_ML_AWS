"""Verify the public forecast from CI without inference or cloud credentials."""

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from src.contracts.upcoming_status import due_inactive_teams, team_kickoffs
from src.maintenance.control import fetch_public, forecast_problems


def check(url, *, expected=None, fetch=fetch_public, sleep=time.sleep):
    origin = urlsplit(url)
    if (
        origin.scheme != "https"
        or not origin.hostname
        or origin.username is not None
        or origin.query
        or origin.fragment
        or origin.path not in ("", "/")
    ):
        raise ValueError("Set SERVICE_URL to the public HTTPS origin")
    if expected is not None and not expected.get("generated_at"):
        raise ValueError("Expected forecast has no generation timestamp")
    # Allow two full one-minute serving polls after a successful upload.
    attempts = 6 if expected else 2
    for attempt in range(attempts):
        try:
            payload = fetch(url)
            if expected and any(
                payload.get(k) != expected.get(k)
                for k in (
                    "generated_at",
                    "input_signature",
                    "roster_release_id",
                    "available",
                    "season",
                    "week",
                )
            ):
                raise ValueError("The public feed has not installed the published forecast")
            now = datetime.now(UTC)
            # Verification confirms the exact build propagated. The scheduled
            # monitor owns list deadlines, which can pass during propagation.
            problems = forecast_problems(payload, now, check_inactives=expected is None)
            if expected is None and payload.get("available"):
                games = team_kickoffs(payload)
                teams = {row["team"] for row in payload["scoring"]["ppr"]}
                if any(team in teams and kickoff <= now for team, kickoff in games.items()):
                    problems.append("Forecast still lists games that have started")
                if not payload.get("gameday", {}).get("missing_inactive_teams"):
                    covered = (
                        payload.get("sources", {}).get("inactives", {}).get("covered_teams", [])
                    )
                    missing = due_inactive_teams(games, now) - set(covered)
                    if missing:
                        problems.append(
                            "Missing due inactive lists for " + ", ".join(sorted(missing))
                        )
            if problems:
                raise ValueError(" / ".join(problems))
            return payload["generated_at"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            if attempt == attempts - 1:
                raise RuntimeError(f"Public forecast check failed: {exc}") from exc
            sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=Path, help="Just-published forecast file")
    args = parser.parse_args()
    expected = json.loads(args.expected.read_bytes()) if args.expected else None
    print("Verified public forecast", check(os.environ["SERVICE_URL"], expected=expected))


if __name__ == "__main__":
    main()

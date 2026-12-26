"""Unit tests for the Markdown documentation contract checker."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.maintenance import check_docs

pytestmark = pytest.mark.unit


def _init_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    return tmp_path


def test_slugify_and_heading_slugs_include_html_anchors():
    text = (
        "# Overview\n\n"
        '<a id="custom-anchor"></a>\n'
        "## Section One (Details)\n"
        "## Section One (Details)\n"
        "```markdown\n"
        "## Ignored In Fence\n"
        "```\n"
    )
    slugs = check_docs.heading_slugs(text)
    assert "overview" in slugs
    assert "custom-anchor" in slugs
    assert "section-one-details" in slugs
    assert "section-one-details-1" in slugs
    assert "ignored-in-fence" not in slugs


def test_check_budget_wording_and_dated_status_headings():
    budget_findings = list(check_docs.check_budget("AGENTS.md", 9_000))
    assert len(budget_findings) == 1
    assert budget_findings[0].rule == "budget"

    wording_findings = list(check_docs.check_wording("README.md", "Ships in pending PR #999.\n"))
    assert len(wording_findings) == 1
    assert wording_findings[0].rule == "wording"

    heading_findings = list(check_docs.check_headings("docs/guide.md", "## Status 2026-12-25\n"))
    assert len(heading_findings) == 1
    assert heading_findings[0].rule == "headings"


def test_check_repo_detects_broken_links_paths_and_pointers_and_passes_clean_repo(tmp_path: Path):
    clean = _init_repo(
        tmp_path / "clean",
        {
            "README.md": "# Repo\n\nSee [Guide](docs/guide.md#details) and `src/mod.py`.\n",
            "docs/guide.md": "# Guide\n\n## Details\n\nImplemented in `src/mod.py`.\n",
            "src/mod.py": "# See docs/guide.md for details.\n",
        },
    )
    assert check_docs.main(["--root", str(clean)]) == 0

    broken = _init_repo(
        tmp_path / "broken",
        {
            "README.md": (
                "# Repo\n\n"
                "Unmerged note.\n"
                "See [Missing](docs/nope.md) and [BadAnchor](docs/guide.md#missing).\n"
                "And `src/missing_module.py`.\n"
            ),
            "docs/guide.md": "# Guide\n\n## Current Status (December 2026)\n",
            "src/mod.py": "# Broken pointer to docs/does-not-exist.md\n",
        },
    )
    findings = check_docs.run(broken, check_all_code_paths=True)
    rules = {finding.rule for finding in findings}
    assert {"wording", "links", "paths", "headings", "pointers"} <= rules
    assert check_docs.main(["--root", str(broken), "--all-paths"]) == 1

#!/usr/bin/env python3
"""Check the repository-wide Markdown documentation contract (stdlib-only).

Hard rules (any finding exits 1):
  budget    Tracked instruction, guide, and infra Markdown files listed in
            ``DOC_MAX_BYTES`` stay within their UTF-8 byte budgets.
  wording   Top-level instruction and entry docs describe merged work only:
            no ``pending PR #N``, ``unmerged``, or ``not yet merged``.
  links     Relative Markdown links and images resolve inside the repository,
            and ``#anchor`` fragments match either a GitHub heading slug or an
            explicit HTML ``<a id="...">`` / ``<a name="...">`` anchor.
  paths     Repository paths (under ``src/``, ``scripts/``, ``infra/``,
            ``tests/``, ``docs/``, ``agent-guides/``, ``agent-workflows/``)
            inside inline code or fenced blocks are tracked files/directories
            in exact case (excluding gitignored or placeholder/wildcard paths).
  pointers  A tracked non-Markdown file citing ``docs/*.md``,
            ``agent-guides/*.md``, or ``agent-workflows/*.md`` names an
            existing tracked file.
  headings  Headings containing ``status`` carry no date (so anchors remain
            stable across updates).

Frozen historical directories (``todo/``, ``benchmark_history/``, routines,
and fixtures) are excluded from active link/path checks.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

DOC_MAX_BYTES: dict[str, int] = {
    "AGENTS.md": 8_192,
    "CLAUDE.md": 4_096,
    "CODEX.md": 4_096,
    "GEMINI.md": 4_096,
    "agent-workflows/operating-lessons.md": 4_096,
    "agent-guides/operations.md": 16_000,
    "agent-guides/delivery.md": 16_000,
    "agent-guides/context-maintenance.md": 12_000,
    "infra/README.md": 12_000,
}
WORDING_FILES = ("AGENTS.md", "CLAUDE.md", "CODEX.md", "GEMINI.md", "README.md")
WORDING = re.compile(
    r"pending \[?PR #\d|\bunmerged\b|not yet merged",
    re.IGNORECASE,
)
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATED = re.compile(rf"\b(?:{MONTHS})\b|\b20\d\d\b|\d{{4}}-\d{{2}}-\d{{2}}")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
HTML_ANCHOR = re.compile(r"""<a\s+[^>]*\b(?:id|name)=["']([^"']+)["']""", re.IGNORECASE)
FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_LABEL_ATOM = r"(?:\\.|[^\[\]\n]|\n(?!\s*\n))"
_LABEL = rf"(?:{_LABEL_ATOM}|\[{_LABEL_ATOM}*\])*"
LINK = re.compile(rf"(?<!\!)\[({_LABEL})\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
IMAGE = re.compile(rf"!\[({_LABEL})\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
INLINE_CODE = re.compile(r"(`+)(?:(?!\1|\n\s*\n)[\s\S])*?\1")
REPO_PATH = re.compile(
    r"(?<![\w./~$:-])(?:src|scripts|infra|tests|docs|agent-guides|agent-workflows)/[A-Za-z0-9_./-]*[A-Za-z0-9_/]"
)
PARTIAL_PATH_NEXT = frozenset("*<{[$")
DOC_POINTER = r"(docs|agent-guides|agent-workflows)/[A-Za-z0-9_./-]+\.md"
UNCHECKED_PREFIXES = (
    "todo/",
    "benchmark_history/",
    "tests/",
    ".claude/routines/",
    ".codex/automations/",
    ".agents/routines/",
)
# Historical narratives intentionally mention removed/pre-migration paths or dates.
HISTORICAL_DOCS = frozenset(
    {
        "docs/architecture-history.md",
        "docs/adr/CHANGELOG.md",
        "docs/rb_feature_history.md",
        "TODO.md",
    }
)
POINTER_UNCHECKED = (
    "todo/",
    "benchmark_history/",
    "tests/tooling/test_check_docs.py",
    "tests/test_agent_context.py",
    "tests/test_wiki.py",
    "tests/scripts/test_pre_pr_bench_check.py",
    "tests/scripts/test_scope_positions.py",
    "tests/test_app_gaps.py",
)
SLUG_REMOVE = re.compile(r"[\u2000-\u206F\u2E00-\u2E7F\\'!\"#$%&()*+,./:;<=>?@\[\]^`{|}~]")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    message: str

    def render(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} (error): {self.message}"


def tracked_paths(root: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Return tracked files and ancestor directories in exact case."""
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    files = frozenset(name for name in out if name)
    directories = frozenset(
        str(parent) for name in files for parent in PurePosixPath(name).parents if parent.name
    )
    return files, directories


def ignored_paths(root: Path, candidates: Iterable[str]) -> set[str]:
    names = sorted(set(candidates))
    if not names:
        return set()
    result = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "-z", "--stdin"],
        input="\0".join(names) + "\0",
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git check-ignore failed: {result.stderr.strip()}")
    return {name for name in result.stdout.split("\0") if name}


def body_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(1-based line number, line)`` outside fenced code blocks."""
    fence: str | None = None
    for number, line in enumerate(text.split("\n"), start=1):
        match = FENCE.match(line)
        if match:
            marker, rest = match.group(1), match.group(2)
            if fence is None and (marker[0] != "`" or "`" not in rest):
                fence = marker
                continue
            if fence and marker[0] == fence[0] and len(marker) >= len(fence) and not rest.strip():
                fence = None
                continue
        if fence is None:
            yield number, line


def slugify(heading: str) -> str:
    text = LINK.sub(r"\1", heading)
    text = text.strip().lower()
    text = SLUG_REMOVE.sub("", text)
    return text.replace(" ", "-")


def heading_slugs(text: str) -> set[str]:
    """Collect GitHub-style heading slugs and explicit HTML ``<a id=...>`` anchors."""
    seen: dict[str, int] = {}
    slugs: set[str] = set()
    for _, line in body_lines(text):
        for anchor_match in HTML_ANCHOR.finditer(line):
            slugs.add(anchor_match.group(1))
        match = HEADING.match(line)
        if not match:
            continue
        slug = slugify(match.group(2))
        count = seen.get(slug, 0)
        candidate = slug if count == 0 else f"{slug}-{count}"
        while candidate in slugs:
            count += 1
            candidate = f"{slug}-{count}"
        seen[slug] = count + 1
        slugs.add(candidate)
    return slugs


def check_budget(relative_path: str, byte_count: int) -> Iterator[Finding]:
    limit = DOC_MAX_BYTES.get(relative_path)
    if limit is not None and byte_count > limit:
        yield Finding(
            relative_path,
            1,
            "budget",
            f"{relative_path} is {byte_count:,} UTF-8 bytes; limit is {limit:,} bytes",
        )


def check_wording(relative_path: str, prose: str) -> Iterator[Finding]:
    if relative_path not in WORDING_FILES:
        return
    for number, line in enumerate(prose.split("\n"), 1):
        for match in WORDING.finditer(line):
            yield Finding(
                relative_path, number, "wording", f"describes unmerged work: {match.group(0)!r}"
            )


def check_headings(relative_path: str, prose: str) -> Iterator[Finding]:
    for number, line in enumerate(prose.split("\n"), 1):
        match = HEADING.match(line)
        if match and "status" in match.group(2).lower() and DATED.search(match.group(2)):
            yield Finding(
                relative_path,
                number,
                "headings",
                f"status heading carries a date: {match.group(2)!r}",
            )


def check_links(
    root: Path, relative_path: str, text: str, masked: str, slug_cache: dict[Path, set[str]]
) -> Iterator[Finding]:
    source = root / relative_path
    own_slugs = slug_cache.get(source)
    if own_slugs is None:
        own_slugs = heading_slugs(text)
        slug_cache[source] = own_slugs
    matches = sorted([*LINK.finditer(masked), *IMAGE.finditer(masked)], key=lambda m: m.start())
    for match in matches:
        target = match.group(2)
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        number = 1 + masked.count("\n", 0, match.start())
        path_part, _, anchor = target.partition("#")
        anchor = unquote(anchor)
        if not path_part:
            if anchor and anchor not in own_slugs:
                yield Finding(
                    relative_path,
                    number,
                    "links",
                    f"anchor #{anchor} is not a heading or anchor of this file",
                )
            continue
        resolved = (source.parent / unquote(path_part)).resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            yield Finding(relative_path, number, "links", f"target leaves the repository: {target}")
            continue
        if not resolved.exists():
            yield Finding(relative_path, number, "links", f"target does not exist: {target}")
            continue
        if anchor:
            if resolved.suffix.lower() != ".md" or not resolved.is_file():
                yield Finding(
                    relative_path, number, "links", f"anchor on a non-Markdown target: {target}"
                )
                continue
            slugs = slug_cache.get(resolved)
            if slugs is None:
                slugs = heading_slugs(resolved.read_text(encoding="utf-8"))
                slug_cache[resolved] = slugs
            if anchor not in slugs:
                yield Finding(
                    relative_path,
                    number,
                    "links",
                    f"anchor #{anchor} is not a heading or anchor of {path_part}",
                )


def split_markdown(text: str) -> tuple[str, list[tuple[int, str]]]:
    """Separate prose and code spans while preserving 1-based source line numbers."""
    lines = text.split("\n")
    kept = {number for number, _ in body_lines(text)}
    code: list[tuple[int, str]] = []
    for number, line in enumerate(lines, 1):
        if number not in kept:
            code.append((number, line))
            lines[number - 1] = ""
    unfenced = "\n".join(lines)

    def mask(match: re.Match[str]) -> str:
        ticks = len(match.group(1))
        first = 1 + unfenced.count("\n", 0, match.start())
        code.extend(enumerate(match.group(0)[ticks:-ticks].split("\n"), first))
        return re.sub(r"[^\n]", " ", match.group(0))

    prose = INLINE_CODE.sub(mask, unfenced)
    return prose, code


def check_code_paths(
    root: Path,
    relative_path: str,
    code: list[tuple[int, str]],
    tracked: tuple[frozenset[str], frozenset[str]],
) -> Iterator[Finding]:
    files, directories = tracked
    missing: list[tuple[int, str]] = []
    for number, segment in code:
        for match in REPO_PATH.finditer(segment):
            token = match.group(0)
            if segment[match.end() : match.end() + 1] in PARTIAL_PATH_NEXT:
                continue
            if ".." in token.split("/"):
                yield Finding(relative_path, number, "paths", f"code path uses '..': {token}")
                continue
            name = token.rstrip("/")
            known = name in directories or (not token.endswith("/") and name in files)
            if not known:
                missing.append((number, token))
    ignored = ignored_paths(root, (token for _, token in missing))
    for number, token in missing:
        if token not in ignored:
            yield Finding(
                relative_path, number, "paths", f"code path is not a tracked file: {token}"
            )


def check_pointers(root: Path, files: frozenset[str]) -> Iterator[Finding]:
    """Verify doc pointers cited in tracked non-Markdown files."""
    excluded = [f":(exclude){prefix}" for prefix in POINTER_UNCHECKED]
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "grep",
            "-I",
            "-n",
            "-o",
            "-E",
            DOC_POINTER,
            "--",
            ".",
            ":(exclude)*.md",
            *excluded,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git grep failed: {result.stderr.strip()}")
    for line in result.stdout.splitlines():
        path, number, target = line.rsplit(":", 2)
        if target not in files:
            yield Finding(
                path, int(number), "pointers", f"names a document that is not tracked: {target}"
            )


def run(root: Path, *, check_all_code_paths: bool = False) -> list[Finding]:
    findings: list[Finding] = []
    slug_cache: dict[Path, set[str]] = {}
    tracked = tracked_paths(root)
    files, _ = tracked
    findings.extend(check_pointers(root, files))
    # Enforce inline/fenced code path validity on active operational entrypoints & guides
    # (and optionally every active doc via --all-paths). Historical ADRs keep historical refs.
    path_checked_roots = (
        "AGENTS.md",
        "CLAUDE.md",
        "CODEX.md",
        "GEMINI.md",
        "infra/README.md",
        "agent-guides/",
    )
    for relative_path in sorted(files):
        if not relative_path.endswith(".md") or relative_path.startswith(UNCHECKED_PREFIXES):
            continue
        if relative_path in HISTORICAL_DOCS:
            continue
        path = root / relative_path
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        findings.extend(check_budget(relative_path, path.stat().st_size))
        prose, code = split_markdown(text)
        findings.extend(check_wording(relative_path, prose))
        findings.extend(check_headings(relative_path, prose))
        if check_all_code_paths or relative_path.startswith(path_checked_roots):
            findings.extend(check_code_paths(root, relative_path, code, tracked))
        findings.extend(check_links(root, relative_path, text, prose, slug_cache))
    return sorted(findings, key=lambda f: (f.path, f.line, f.rule))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root (default: parent of scripts/)",
    )
    parser.add_argument("--all-paths", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    findings = run(args.root, check_all_code_paths=args.all_paths)
    for finding in findings:
        print(finding.render())
    print(f"check_docs: {len(findings)} error(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())

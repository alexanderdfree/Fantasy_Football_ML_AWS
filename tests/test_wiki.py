"""Flask API contract tests for /api/wiki/* routes.

Mirrors the marker convention in tests/test_app.py — these cross the Flask
boundary via test_client() and so are tagged `integration`.
"""

from __future__ import annotations

import pytest

from src.serving import wiki

pytestmark = pytest.mark.integration


class TestWikiIndex:
    def test_returns_200_and_list(self, client):
        r = client.get("/api/wiki/index")
        assert r.status_code == 200
        assert r.is_json
        body = r.get_json()
        assert isinstance(body, list)
        assert len(body) == len(wiki.WIKI_DOCS)
        assert {row["slug"] for row in body} == wiki.WIKI_DOCS.keys()

    def test_each_entry_has_required_fields(self, client):
        body = client.get("/api/wiki/index").get_json()
        for entry in body:
            assert set(entry) == {"slug", "name", "group"}
            assert entry["slug"]
            assert entry["name"]
            assert entry["group"]

    def test_includes_architecture_default(self, client):
        body = client.get("/api/wiki/index").get_json()
        slugs = {e["slug"] for e in body}
        assert "architecture" in slugs, "ADR-001 is the default landing page"

    def test_includes_autoregistered_adr_decisions(self, client):
        # docs/adr/*.md are auto-globbed into WIKI_DOCS with digit-leading slugs,
        # so a new per-decision ADR appears in the wiki without a manual entry.
        body = client.get("/api/wiki/index").get_json()
        adr = [e for e in body if e["slug"][:1].isdigit()]
        assert len(adr) >= 17, "all per-decision ADR files should auto-register"
        assert all(e["group"] == "Architecture Decisions" for e in adr)


class TestWikiPage:
    def test_known_slug_returns_rendered_html(self, client):
        r = client.get("/api/wiki/architecture")
        assert r.status_code == 200
        body = r.get_json()
        assert set(body) == {"slug", "name", "group", "html"}
        assert body["slug"] == "architecture"
        # `toc` extension adds id attributes, so match the open tag with optional attrs.
        assert "<h1" in body["html"] and "</h1>" in body["html"]
        assert "ADR-001" in body["html"]

    def test_unknown_slug_returns_404(self, client):
        r = client.get("/api/wiki/this-doc-does-not-exist")
        assert r.status_code == 404
        assert r.is_json
        assert r.get_json() == {"error": "Unknown doc"}

    def test_intra_wiki_links_get_rewritten(self, client):
        # ADR-001 contains links like `[batch_design.md](batch_design.md)`
        # which the server-side rewriter should turn into `#wiki:batch-design`.
        body = client.get("/api/wiki/architecture").get_json()
        assert "#wiki:batch-design" in body["html"]

    def test_adr_decision_page_renders(self, client):
        # Per-decision ADR files (docs/adr/*.md) auto-register with a digit-leading
        # slug and must render like any other wiki doc.
        slug = "0017-platform-autodetection-per-arch-optimization-policy"
        r = client.get(f"/api/wiki/{slug}")
        assert r.status_code == 200
        body = r.get_json()
        assert body["slug"] == slug
        assert "ADR-0017" in body["html"]


class TestWikiRegistryIntegrity:
    def test_every_registered_doc_file_exists(self):
        """Catches typos in WIKI_DOCS paths and accidental file removals.

        A Dockerfile that fails to copy a registered doc would still pass this
        test (it runs against the repo, not the deploy artifact), but at least
        a path typo or a deleted file won't slip through.
        """
        import os

        # WIKI_DOCS paths are repo-root-relative (e.g. "docs/ARCHITECTURE.md").
        # After the src/ migration the wiki module lives at src/serving/wiki.py,
        # so repo root is two parents up from its file location — must match
        # the resolution _render_wiki_doc() uses.
        app_dir = os.path.dirname(os.path.abspath(wiki.__file__))
        repo_root = os.path.abspath(os.path.join(app_dir, "..", ".."))
        missing = [
            (slug, meta["path"])
            for slug, meta in wiki.WIKI_DOCS.items()
            if not os.path.isfile(os.path.join(repo_root, meta["path"]))
        ]
        assert not missing, f"WIKI_DOCS references missing files: {missing}"

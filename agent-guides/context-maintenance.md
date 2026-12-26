# Context and memory maintenance

## Placement and retrieval

- `AGENTS.md` is the provider-neutral startup router, with an 8 KiB UTF-8 budget.
  Keep each provider root (`CLAUDE.md`, `CODEX.md`, `GEMINI.md`) under 4 KiB.
  Preserve critical constraints in the entrypoint and link specialized rules.
  Compatibility routers such as `agent-workflows/operating-lessons.md` also stay
  under 4 KiB; they preserve old links without copying the full rules again.
  Raising the loader limit is not a substitute for deciding what belongs there.
- Put a detailed operational rule in the matching `agent-guides/` topic. Read
  only that topic's relevant sections. Give a new topic a route in the index.
- Architectural choices belong in their ADR, with an index/changelog update.
  Existing decisions should be amended rather than re-explained in several files.
- Keep only open work in TODO and its linked plan's recommendations. Delete
  superseded recommendations when work ships or is rejected; retain the dated
  results in the investigation or incident record. Record each resolved incident
  once under `todo/fixed-archive/`, indexed by its original/descriptive heading.
  Preserve File(s), What, Fix and Lesson plus dated evidence. Historical commands,
  paths and measurements may remain there, clearly labeled as historical.
- Search indexes first; read matching incident records, not the whole archive.

## Evidence and duplication

Before adding a lesson, search the topic guide, ADR, active plan and archive for
the same rule. Update or link the existing source. Keep conditions, exceptions,
approval boundaries and rejected alternatives that explain the decision.
Omit repeated narratives from active guidance, while retaining the evidence in
the incident or investigation record. Do not erase history to make a file small.

When consolidating, map removed sections to their retained destination or explain
why they are superseded. Verify moved relative links, old fragment destinations,
and any tests/CI allowlists that name the old path. A matching metric is evidence,
not proof of data identity; do not strengthen an observation into a universal rule.

Keep operational facts close to their source: code/config for implementations,
ADRs for intended decisions, and live state for deployed flags, quotas, versions
and results. Dated observations must retain their date/regime. Check the current
source when answering a current-state question; reconcile conflicting sources.

## Memory

- Global summaries contain durable user preferences and one concise retrieval
  pointer per project. Keep project implementation facts and debugging narratives
  behind those pointers; the relevant guide owns the reusable rule. When a rule
  changes, remove its superseded memory prescription instead of adding a second
  competing copy. Preserve dated incident evidence outside reusable summaries.
- Treat settings, model catalogs, quotas, paths and run metrics as dated recall.
  Never restore a historical value merely because it appears in memory. Verify
  the effective user/project/runtime layers before describing or changing it.
- Follow the active provider's memory-write rules. For Codex, write a note
  only on explicit request, under the notes directory specified by the active
  session. Leave generated indexes and summaries untouched. The
  [sync script](../scripts/agent-memory-sync.sh) can target a different tree.
  Verify its paths separately. A note alone cannot confirm that consolidation
  or an existing session has refreshed.
- Claude's generated memory index comes from topic `index_line` frontmatter;
  retain that metadata. Gemini's memory remains private local Markdown. Sync
  details are in the provider references and SETUP.md. Never commit personal
  memory or credentials to this repository.

## Validation and budgets

- Run `pytest tests/test_agent_context.py` for startup budgets, provider
  imports and incident routes. Check changed links and heading fragments
  separately. Compare moved constraints and evidence against the base commit.
- For wiki pages, run `pytest tests/test_wiki.py`. Check the
  [registry and renderer](../src/serving/wiki.py), [image inputs](../Dockerfile)
  and [deployment filters](../.github/workflows/deploy.yml) when moving files.
  ADRs register automatically. Other pages need a registry entry for in-app
  navigation. Wiki Markdown can redeploy even on a docs-only change.
- Keep large historical records available on demand. Verify the next task's
  loaded plugin catalog separately from the files installed on disk.

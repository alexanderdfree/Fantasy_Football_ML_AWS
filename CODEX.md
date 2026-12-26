@AGENTS.md

# Codex

Use the provider reference for the mechanism you need.

- [Start in a fresh worktree](agent-guides/providers/codex.md#fresh-worktree-launcher)
  and check [hook trust and coverage](agent-guides/providers/codex.md#hooks).
- For a PR, follow [delivery](agent-guides/delivery.md#pr-and-merge-gates),
  the [deterministic gate](.codex/prompts/pre-pr-gate.md),
  [scope judge](.agents/skills/pre-pr-judge/SKILL.md) and
  [post-PR review](.codex/prompts/post-pr-followup.md). Preserve owner approval
  gates and merge only when authorized.
- [Skills and legacy aliases](agent-guides/providers/codex.md#skills-and-slash-prompts)
  use shared instructions in [agent-workflows/](agent-workflows/).
  [Audit wrappers](agent-guides/providers/codex.md#audit-automation-wrapper)
  point to [routine instructions](routines/).
- Check the [memory write policy](agent-guides/context-maintenance.md#memory)
  separately from [sync mechanics](agent-guides/providers/codex.md#auto-memory).

# Agent guidance index

[AGENTS.md](../AGENTS.md) is the shared startup entrypoint and routing table.
Use the links below on demand. Search for the task or symbol and read the
matching sections. [Setup](../SETUP.md) has runnable commands.

| Topic | Reference |
|---|---|
| Repository shape and six-position symmetry | [Project layout](project.md) |
| Features, targets, losses, attention contracts | [Modeling](modeling.md) |
| Rejected approaches and conditions for reconsideration | [Stop rules](stop-rules.md) |
| Tests, training, tuning and ablations | [Experiments](experiments.md) · [Exact result reuse](experiments.md#exact-result-reuse) |
| Accuracy and model comparisons | [Production path](validation.md#production-path) · [Evaluation cohorts](validation.md#evaluation-cohorts) |
| Data releases, build plans and serving | [Publication runbook](../docs/training-build-plans.md) · [Serving](operations.md#serving-and-publication) |
| Hardware, dtype, GPU and CPU policy | [Platform](platform.md) |
| CI, training orchestration and missing checks | [Operations](operations.md) |
| Worktree, Git, PR, review and merge workflow | [Delivery](delivery.md) |
| Investigation and communication discipline | [Investigation](investigation.md) |
| Local environments and validation gates | [Environment](environment.md) |
| Provider mechanisms | [Capability boundaries](providers/capabilities.md), [Claude](providers/claude.md), [Codex](providers/codex.md), [Gemini](providers/gemini.md) |
| Instruction/memory maintenance | [Context policy](context-maintenance.md) |

The [ADR index](../docs/ARCHITECTURE.md) owns architectural decisions. The
[fixed-issue index](../todo/fixed-archive.md) owns historical incident evidence.
Their details should be linked, not copied into every provider file or memory.

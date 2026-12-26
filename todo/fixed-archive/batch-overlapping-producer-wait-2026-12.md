### [FIXED] A superseded automatic Batch run repeated a newer training fleet

**File(s)** — [train-batch.yml](../../.github/workflows/train-batch.yml),
[coalesce_batch.py](../../src/orchestration/coalesce_batch.py), PR #1680.

**What** — The immutable data gate released two six-position plans for the
same dataset on December 26 UTC. The older run `51890291357` submitted
about five seconds after its descendant `51891924945`.
All 18 older Batch jobs succeeded. Cache construction then correctly rejected
the superseded QB artifact. The workflow's same-commit key could not catch
this cross-commit overlap.

**Fix** — Advertise automatic plans after data selection. A predecessor can
wait for an already announced, compatible descendant and skip when the newer
success marker, approved heads, receipts and verified snapshot agree. Keep
the original submission path on missing or inconclusive evidence. The
[publication tests](../../tests/orchestration/test_coalesce_batch.py)
exercise the six-position path in memory. The [S3 replay](../validation/aws-resources-2026-12-26.md)
skipped only the covered plan and submitted normally when the snapshot
was corrupt. Production savings depend on how often these overlaps occur.

**Lesson** — Check publication eligibility after long prerequisites. Never
infer a deployable successor from workflow start order or a candidate hint.
If the newer plan announces after the check, both fleets can still run.

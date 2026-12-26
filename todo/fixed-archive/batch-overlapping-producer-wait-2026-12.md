### [FIXED] A superseded automatic Batch run repeated a newer training fleet

**File(s)** — [train-batch.yml](../../.github/workflows/train-batch.yml),
[coalesce_batch.py](../../src/orchestration/coalesce_batch.py), commit
`792b75f0` on the implementation branch of [#1680](https://github.com/owner/Fantasy_Football_ML_AWS/pull/1680).

**What** — The immutable data gate released two six-position plans for the
same dataset on December 26 UTC. The [older source](https://github.com/owner/Fantasy_Football_ML_AWS/actions/runs/51890291357)
submitted about five seconds after its [descendant](https://github.com/owner/Fantasy_Football_ML_AWS/actions/runs/51891924945).
All 18 older Batch jobs succeeded. Cache construction then correctly rejected
the superseded QB artifact. The workflow's same-commit key could not catch
this cross-commit overlap.

**Fix** — Advertise automatic plans after data selection. A predecessor can
wait for an already announced, compatible descendant and skip when the newer
success marker, approved heads, receipts and verified snapshot agree. Keep
the original submission path on missing or inconclusive evidence. The
[publication tests](../../tests/orchestration/test_coalesce_batch.py)
exercise the six-position path in memory. Live savings remain unmeasured.

**Lesson** — Check publication eligibility after long prerequisites. Never
infer a deployable successor from workflow start order or a candidate hint.
If the newer plan announces after the check, both fleets can still run.

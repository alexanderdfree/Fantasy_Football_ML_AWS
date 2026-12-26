### [FIXED] Split promotion could write through a symlink in the parent checkout

**File(s)** `scripts/agent-hooks-lib.sh` and
`tests/scripts/test_provider_guard_integrity.py`. Reproduced on the
implementation merged in #1668 (`cb81e675`). The follow-up fix is `dfc3b108`.

**What** The post-merge hooks skipped a linked source split directory but
followed links in the destination and individual files. In temporary Git
fixtures both providers replaced external files through linked parent paths
and copied from a linked source parquet.

**Fix** Check `data`, `data/splits` and all three split files in both
checkouts for symlinks before copying any file. Skip the whole promotion
when a link is present.

**Lesson** Check both ends of every copy before updating the first member
of a dataset. A linked test file can otherwise leave train and validation
from a different run.

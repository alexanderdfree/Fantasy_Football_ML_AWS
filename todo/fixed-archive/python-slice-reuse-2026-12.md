### [FIXED] Python 3.15 slice constants disabled exact experiment reuse

**File(s)** [reuse_identity.py](../../src/training/reuse_identity.py) and
[test_reuse.py](../../tests/training/test_reuse.py). The original identity
implementation shipped in ca24e526.

**What** During the Python 3.15 upgrade, all six position tests fitted twice
on identical inputs. CPython folded constant slices into `co_consts`. The
identity encoder rejected the slice, so the cache correctly fell back to
fresh execution on every call.

**Fix** Encode the start, stop and step recursively with a slice tag. Check
that functions differing in any one of those values have distinct identities.
The [pipeline replay tests](../../tests/training/test_reuse_pipeline.py)
compare fresh and cached predictions, metrics and model files.

**Lesson** Recheck both cache hits and invalidation after an interpreter
upgrade. A successful fit can conceal a disabled cache.

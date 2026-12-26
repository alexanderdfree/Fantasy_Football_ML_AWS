### [FIXED] Reloads changed input identities and could omit the serving generation

The [PR #1680 Spot trials](../validation/aws-resources-2026-12-26.md) exposed
three independent ways that repeat runs could appear to use different data.

- **Input construction.** A set iteration changed the order of floating-point
  sums when the Python hash seed changed. [Season preparation](../../src/features/engineer.py)
  now uses a stable player order. The [regression cases](../../tests/test_engineer_windows.py)
  exercise opposite traversal orders. Keep the regenerated release under its
  own identity, even when the differences disappear at model precision.
- **Cache keys.** Raw Python code serialization includes interning details
  that can differ between source and bytecode imports. [Feature caching](../../src/shared/feature_cache.py)
  uses the training reuse code identity and a new key version. Check both
  [stable identities and invalidation on helper changes](../../tests/shared/test_feature_cache.py).
- **Cold Gunicorn workers.** A request could arrive before the background
  thread published its snapshot, wait on the cache lock, and then use
  populated data without acquiring a generation for its response. The
  [hydration path](../../src/artifacts/snapshot_runtime.py) pins the matching
  published object while holding that lock. The [threaded tests](../../tests/serving/test_state.py)
  check request identity. The [capacity probe](../../src/analysis/serving_load.py)
  also checks the API generation on every measured data route.

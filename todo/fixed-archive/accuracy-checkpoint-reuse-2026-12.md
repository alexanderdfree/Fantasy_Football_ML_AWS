### [FIXED] An equal-size checkpoint replacement could reuse stale accuracy results

During the RMSE rollout, the Spot unit suite reproduced a cache hit after
replacing the weights. A same-size rewrite within one filesystem clock tick
could retain every input to the memoized file hash. Recomputing an error
metric on those cached predictions still graded the previous model.

The [prediction cache](../../src/analysis/prediction_reuse.py) now reads the
model files when identifying a generation. The [six-position test](../../tests/analysis/test_prediction_reuse.py)
holds the metadata fixed and checks both reuse for unchanged weights and
invalidation after an equal-size replacement. It also checks that zero RMSE
survives a cache hit.

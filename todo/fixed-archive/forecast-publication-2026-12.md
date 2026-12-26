### [FIXED] Source gaps displaced forecasts and serving mixed generations

**Files** — `src/prediction/upcoming.py`, `src/serving/routes.py`,
`src/artifacts/snapshot_state.py` and `src/artifacts/snapshot_runtime.py`
(64cdb5cd).

**What** — An empty second slate or roster response could overwrite the
last good local forecast with an unavailable result.
Separately, a worker publication during a readiness request could give the
response body and header different generation IDs. Revocation left model
metadata behind, and a cold metrics request could skip the revocation check.

**Fix** — Return a failed build result without replacing the last good file on
source gaps. Pin one serving generation through the request and clear revoked
metadata. Exercise both local persistence outcomes with the shared invalidation
path introduced by #1672.

**Lesson** — Treat a failed refresh separately from the stored forecast.
Test both cold and warm readers across publication and revocation.

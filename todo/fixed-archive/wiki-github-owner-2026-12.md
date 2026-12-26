### [FIXED] Dashboard wiki source links used the placeholder GitHub owner

**File(s)** `.github/workflows/deploy.yml`, `infra/aws/bootstrap.sh` and
`infra/aws/task-definition.json`. The placeholder default was introduced in
`src/serving/benchmark_history.py` by 71a821d8.

**What** On 2026-12-26, ECS revision 629 served all 45 expected wiki pages.
The 222 in-wiki links resolved, but 792 outbound references used the placeholder
GitHub owner. The contributor guidance link returned HTTP 404. The task lacked
both repository environment variables read by `src/serving/benchmark_history.py`.

**Fix** Pass the deploying repository to the application container as
`BENCHMARK_REPO_SLUG`. Bootstrap renders its template separately. See the
[serving runbook](../../infra/aws/README.md) for both paths.

**Lesson** Matching rendered HTML can reproduce the same bad default in
both environments. Check the running task's repository setting and follow
links from the public wiki to actual GitHub files and directories.

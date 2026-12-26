### [FIXED] Opening the dashboard template from disk stalled at the loading screen

- **File(s)** — `src/serving/templates/index.html`, `src/serving/frontend/preview/`
  and `src/serving/frontend/tests/preview.spec.js`. Observed on the dashboard
  from `b87ef67ae37ca61caa7b3639c6e85fbdf3bf81e0`.
- **What** — Opening the Flask template as a file resolved `/static/` at the
  filesystem root. React never mounted to remove the loading screen, and the
  page had no API server.
- **Fix** — Route local file opens to the [offline preview](../../src/serving/frontend/README.md#offline-preview).
  Test opening the template and a standalone export without a server, and
  verify that HTTP still uses the upcoming-week endpoint.
- **Lesson** — HTTP browser tests cover the deployed entry point. Exercise
  direct file opens separately, including an export moved away from its assets.

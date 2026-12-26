# Dashboard sources and client contracts

Edit the [React sources](src/) and rebuild the committed `../static/js/app.js`
with [esbuild](build.mjs). Never edit the bundle directly. Commit the rebuilt
bundle with any source changes that affect it.

## Offline preview

Open [the dashboard template](../templates/index.html) directly from a local
checkout. File URLs open the Model guide by default. The sidebar and mobile
menu let you explore all eleven pages with synthetic examples. The preview uses
the committed React bundle and Chart.js without Flask, models or network access.
The example scores, comparisons, release notes and wiki excerpts only illustrate
the interface. Some details, including individual stat breakdowns, are unavailable.

To create a portable copy, run `npm run preview` in this directory. Open or
copy `Dashboard-Preview.html` anywhere. The export uses Node built-ins and
embeds the same scripts and stylesheet. Rebuild the React bundle first if
you have edited the sources. Keep the generated HTML out of version control.

For real results use the [Flask dashboard](../../../SETUP.md#run-the-flask-app-locally)
over HTTP. A missing API response never switches that dashboard to sample data.
The [2026 tracker](../../../SETUP.md#2026-season-tracker) uses a separate
aggregate report built from versioned publications. Its URL is `#season-accuracy`.

## Build and test

From the repository root with Node.js 26 (the version used in
[client CI](../../../.github/workflows/client-contracts.yml)), run

```bash
cd src/serving/frontend
npm ci
npm run test:unit
npm run build
npx playwright install chromium
npm test
```

Use `npm run watch` for continuous rebuilds. The unit tests run in Node.
Playwright serves the real bundle and vendored assets on `127.0.0.1:4173`
and intercepts API calls using local fixtures. Browser tests cover desktop
and mobile layouts, scoring changes, degraded forecasts, missing or malformed
snapshots, player details, comparison metadata and unsupported API versions.

## Data loading

[useJSON](src/hooks/useJSON.js) ties responses to the active URL. Reports that
share a cache across page visits reuse pending requests and successful replies.
Player details and breakdowns load on demand. [Upcoming projections](src/lib/upcomingWeek.js)
and [training runs](src/views/History.jsx) revalidate independently so a failed
refresh can leave the last successful data visible.

The upcoming board hides games at scheduled kickoff, even if a refresh
fails. Players with unverified kickoff times stay visible. The board reports
missing inactive lists in the final 90 minutes. Expand **Expert coverage at
publication** to check how many rows each provider matched by position and
scoring format. An unprojected backup has a blank value. Player details keep
the current team from the live row alongside season-labelled historical
statistics.

### NFL rosters

With `FF_ROSTER_MODE=active` and `FF_MODEL_S3_BUCKET` set, the dashboard adds
[NFL rosters](src/views/Rosters.jsx) under Players at `#rosters`. The regular
Flask entry point and each Gunicorn worker poll S3 once a minute. The read-only
`/api/rosters` endpoint uses the last verified directory in memory. A failed
refresh leaves that directory visible with a warning. An empty cache returns
503, and a directory over four hours old carries a stale warning even if its
download succeeded. The browser searches and filters locally. Historical
statistics and next-game projections load independently.

## Shared API contract

[api.js](src/api.js) passes version headers and responses to the
[contract validator](src/api-contract.js). Legacy responses without headers
remain readable. Unsupported major versions fail visibly, and absent
forecasts remain distinct from numeric zero.

After a [Python contract](../../contracts/api.py) or response change, check
the generated [contract](src/api-contract.json) and the
[fixtures shared with iOS](../../../ios/Tests/Fixtures/) from the repository
root in the [Python environment](../../../SETUP.md#install).

```bash
python -m src.contracts.export --check
python -m ios.scripts.generate_client_fixtures --check
python -m ios.scripts.generate_comparison_fixture --check
```

For an intentional change, omit `--check` on the affected command to regenerate
its output, inspect the diff and rebuild the bundle. The
[fixture tests](../../../tests/test_client_fixture_generation.py) check Flask
responses. The client workflow checks the shared contract, runs Chromium and
[tests the Swift app](../../../ios/README.md#tests).

# FF Predictor — iOS app

A read-only SwiftUI iPhone client for the same [API](../src/contracts/api.py)
as the [web dashboard](../src/serving/frontend/README.md). It shows next-week
projections, season leaders, accuracy, expert comparisons, architecture,
training history and docs. Compare Ridge, NN, Attention NN and LightGBM across
PPR, Half-PPR and Standard scoring.

## Build & run (on a Mac with Xcode 15+)

Use Xcode with an iOS 17 or newer iPhone simulator. Install
[XcodeGen](https://github.com/yonaskolb/XcodeGen) and generate the project from
the repository root. Keep project changes in [project.yml](project.yml).
Git ignores the generated project.

```bash
brew install xcodegen
cd ios
xcodegen generate
open FFPredictor.xcodeproj
```

Set the [API base URL](#api-base-url) before running. The app uses system
frameworks including `URLSession`, Swift Charts and `WKWebView`.

For a manual build without XcodeGen, create a SwiftUI iOS 17 app project.
Replace the template files with `Sources/`, add `Tests/` to the test target
and set `Resources/Info.plist` as the app's Info.plist. The test script below
uses XcodeGen.

### API base URL

[AppConfig](Sources/Networking/AppConfig.swift) falls back to the placeholder
`https://fantasy.example.com` when `API_BASE_URL` is empty. Set the key in
[Resources/Info.plist](Resources/Info.plist) to the host root without `/api`.
For a simulator on the same Mac as [local Flask](../SETUP.md#run-the-flask-app-locally),
use `http://127.0.0.1:5050`. A physical phone needs a host it can reach.
Keep local overrides out of commits.

## Architecture

- [RootView](Sources/App/RootView.swift) gives each tab its own navigation
  stack with a player detail route. The [Wiki index](Sources/Views/Wiki/WikiIndexView.swift)
  opens documents directly. The [theme](Sources/DesignSystem/Theme.swift)
  maps dashboard colors and radii to Swift in dark mode.
- [Models](Sources/Models/) decode API responses. [Shared enums](Sources/Models/Enums.swift)
  map positions, scoring formats and prediction models to API keys.
- [APIClient](Sources/Networking/APIClient.swift) uses typed endpoints,
  `URLSession` and `URLCache`. Stores accept `APIProviding` for transport tests.
- [EndpointStore](Sources/Stores/LoadState.swift) tracks one response per
  request path and query. The Accuracy screen loads three independent responses
  concurrently. Player detail keeps its week breakdown across scoring changes.
  [AppState](Sources/Stores/AppState.swift) persists scoring and model choices
  in `UserDefaults`.

[SnapshotStore](Sources/Stores/SnapshotStore.swift) loads all scoring formats
from one snapshot. [LeadersFilter](Sources/Views/Leaders/LeadersFilter.swift) filters
and sorts the rows on the device. If the snapshot endpoint returns 404,
the app requests predictions for the selected scoring format. Failed refreshes
leave [cached data](Sources/Persistence/SnapshotCache.swift) marked stale.
Request generations prevent late responses from replacing a newer selection.

[NFL Rosters](Sources/Views/More/RostersView.swift) appears under More when
`/api/contract` advertises `rosters_enabled`. The app reads `/api/rosters` on
open and pull-to-refresh. It shows team membership even when a player has no
projection or verified NFL ID. Search and filters run locally.

## Tests

From the repository root, use the [same script as CI](scripts/test.sh) to
generate the project, compile the app and run decoding, transport and store
tests on an available iPhone simulator. Set `FFP_SIMULATOR_ID` to choose a
specific simulator. The script overrides the URL only in the generated test
app so startup requests stay on localhost.

```bash
bash ios/scripts/test.sh
```

[Decoding tests](Tests/DecodingTests.swift) use [JSON fixtures](Tests/Fixtures/).
Older payloads retain backward-compatibility coverage. The
`comparison_current.json` fixture is generated through the local Flask route
with synthetic data, covering all six positions, ESPN, zero metrics, source
exclusions and incomplete reference or forecast coverage. Verify the fixtures
from the repository root in the [Python environment](../SETUP.md#install).
Omit `--check` to regenerate an intentionally changed fixture.

```bash
python -m ios.scripts.generate_comparison_fixture --check
python -m ios.scripts.generate_client_fixtures --check
```

The comparison screen presents the API's sample basis, scoring components,
cohort definitions, and coverage. Older cached responses without those fields
show that the metadata is unavailable. The current comparison uses paired
intervals to identify a winner. The API no longer publishes historical
residual grids or forecast bands.
The client accepts the API's v1 version header and legacy responses without a
header, and rejects unknown major versions before decoding.

Upcoming refreshes every minute while active. A failed refresh keeps the last
response and shows a warning. The device still hides teams at known scheduled
kickoffs, leaving games with unknown start times visible. K and DST filters
follow the remaining projections. Player details keep the live team and
identify the season of the historical results.

## App Store v1

The [listing draft](AppStoreMetadata.md) tracks the intended release metadata,
privacy answers and screenshot list. The example bundle ID and URLs are
placeholders. Flask serves `/privacy` and `/support` on the configured host.

The [app icon](scripts/generate_app_icon.py) uses original artwork. The app
uses initials and glyphs while rights to remote player imagery are unverified.
Version 1 includes no analytics SDK, ads, tracking, accounts or purchases.

## Not in v1 (future)

- `NWPathMonitor` offline banner, iPad layout, widgets, analytics and verified
  third-party player imagery.

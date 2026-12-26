import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";

const fixtures = JSON.parse(readFileSync(new URL("../../../../ios/Tests/Fixtures/client_contract.json", import.meta.url)));
const comparison = JSON.parse(readFileSync(new URL("../../../../ios/Tests/Fixtures/comparison_current.json", import.meta.url)));

async function localAPI(page, { snapshotStatus = 200, snapshot = fixtures.snapshot, playerStatus = 200, version = "1.0" } = {}) {
    // No production/CDN traffic: the actual app assets and all fixtures are local.
    await page.route("**/*", async (route) => {
        const url = new URL(route.request().url());
        if (url.origin !== "http://127.0.0.1:4173") return route.abort();
        if (!url.pathname.startsWith("/api/")) return route.continue();
        let status = 200;
        let body;
        const scoring = url.searchParams.get("scoring") || "ppr";
        if (url.pathname === "/api/snapshot") {
            status = snapshotStatus;
            body = status === 200 ? snapshot : { error: "snapshot not available" };
        } else if (url.pathname === "/api/predictions") body = fixtures.predictions[scoring];
        else if (url.pathname === "/api/comparison") body = comparison;
        else if (url.pathname === "/api/model_architecture") body = fixtures.architecture;
        else if (url.pathname.startsWith("/api/player/")) {
            status = playerStatus;
            body = status === 200 ? fixtures.player[scoring] : { error: "Player unavailable" };
        } else if (url.pathname === "/api/upcoming_week") body = { available: false, reason: "offseason" };
        else body = {};
        return route.fulfill({ status, contentType: "application/json", headers: { "X-FFP-Contract-Version": version }, body: JSON.stringify(body) });
    });
}

function dstSnapshot(teams) {
    const snapshot = structuredClone(fixtures.snapshot);
    for (const scoring of Object.keys(snapshot.scoring)) {
        const base = snapshot.scoring[scoring].find((player) => player.position === "DST");
        snapshot.scoring[scoring] = teams.map((team) => ({
            ...base, player_id: team, name: `${team} D/ST`, team,
            // A stale or unavailable API headshot must not break the local logo.
            headshot: `https://a.espncdn.com/unavailable/${team}.png`,
        }));
    }
    return snapshot;
}

test("all DST player-column icons and team logos decode with external traffic blocked", async ({ page }) => {
    const teams = "ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS JAC LAR OAK SD STL WSH".split(" ");
    await localAPI(page, { snapshot: dstSnapshot(teams) });
    await page.goto("/#predictions");
    for (const selector of [".col-player img.player-headshot", ".col-team img.team-logo"]) {
        const logos = page.locator(`#predictions-body ${selector}`);
        await expect(logos).toHaveCount(teams.length);
        for (const logo of await logos.all()) {
            await logo.scrollIntoViewIfNeeded();
            await expect(logo).toBeVisible();
            await expect.poll(() => logo.evaluate((image) => image.complete && image.naturalWidth === 200)).toBe(true);
        }
    }
});

for (const [team, playerStatus] of [["NO", 200], ["NYG", 404], ["CAR", 200]]) {
    test(`${team} DST detail uses a local logo with player response ${playerStatus}`, async ({ page }) => {
        const snapshot = dstSnapshot([team]);
        for (const rows of Object.values(snapshot.scoring)) {
            rows[0].opponent = team === "NO" ? "NYG" : "NO";
            rows[0].is_home = 1;
        }
        await localAPI(page, { snapshot, playerStatus });
        await page.route("**/api/upcoming_week", (route) => route.fulfill({
            contentType: "application/json",
            body: JSON.stringify({ available: true, season: 2026, week: 6,
                generated_at: new Date().toISOString(), scoring: snapshot.scoring }),
        }));
        if (playerStatus === 200) {
            await page.route("**/api/player/**", (route) => route.fulfill({
                contentType: "application/json",
                body: JSON.stringify({ ...fixtures.player.ppr, position: "DST", team, name: `${team} D/ST`, headshot: "" }),
            }));
        }
        await page.goto("/");
        const row = page.locator(`#homepage-body [data-player-id="${team}"]`);
        const playerIcon = row.locator(".col-player img.player-headshot");
        await expect(playerIcon).toHaveCount(1);
        await expect(playerIcon).toBeVisible();
        await expect.poll(() => playerIcon.evaluate((image) => image.complete && image.naturalWidth === 200)).toBe(true);
        await expect(row.locator(".team-logo")).toHaveCount(2);
        await expect.poll(() => row.locator(".team-logo").evaluateAll((images) => images.every((image) => image.complete && image.naturalWidth === 200))).toBe(true);
        await row.locator(".col-player").click();
        await expect(page.locator("#modal-name")).toHaveText(`${team} D/ST`);
        const logo = page.locator("#modal-headshot");
        await expect(logo).toBeVisible();
        await expect.poll(() => logo.evaluate((image) => image.complete && image.naturalWidth === 200)).toBe(true);
        if (playerStatus === 404) await expect(page.locator("#modal-note")).toContainText("No prior-season");
    });
}

test("a failed logo does not hide a replacement team's image", async ({ page }) => {
    await localAPI(page, { snapshotStatus: 404 });
    let team = "NO";
    await page.route("**/api/predictions?**", (route) => route.fulfill({
        contentType: "application/json",
        body: JSON.stringify({ ...fixtures.predictions.ppr,
            players: [{ ...dstSnapshot([team]).scoring.ppr[0], player_id: "same-row" }], total: 1 }),
    }));
    await page.route("**/static/img/teams/no.png", (route) => route.abort());
    await page.goto("/#predictions");
    const logo = page.locator('[data-player-id="same-row"] .team-logo');
    await expect(logo).toHaveAttribute("src", "/static/img/teams/no.png");
    await expect(logo).toBeHidden();
    team = "NYG";
    await page.locator("#scoring-filter").getByRole("button", { name: "Standard", exact: true }).click();
    await expect(logo).toHaveAttribute("src", "/static/img/teams/nyg.png");
    await expect(logo).toBeVisible();
    await expect.poll(() => logo.evaluate((image) => image.complete && image.naturalWidth === 200)).toBe(true);
});

test("history replaces a failed presentation when accepted results arrive", async ({ page }) => {
    await localAPI(page);
    let accepted = false;
    await page.route("**/api/benchmark_history", route => {
        const value = accepted ? 1 : 9;
        return route.fulfill({
            contentType: "application/json",
            headers: { "X-FFP-Contract-Version": "1.0" },
            body: JSON.stringify({ repo_slug: "owner/repo", rows: [{
                run_id: accepted ? "accepted-row" : "failed-row", training_run_id: "same-run",
                timestamp: "2026-09-10T01:00:00", git_hash: "abcdef0", positions: ["QB"],
                validation_status: accepted ? "accepted" : "validation_failed",
                ridge: [{ position: "QB", mae: value }], nn: [], attn_nn: [], lgbm: [],
                total_elapsed_sec: 1,
            }] }),
        });
    });
    await page.goto("/#history");
    await expect(page.locator("#view-history")).toContainText("Validation failed");
    await expect(page.locator("#history-table-container tbody tr")).toHaveCount(1);
    accepted = true;
    await page.evaluate(() => window.dispatchEvent(new Event("focus")));
    await expect(page.locator("#view-history")).not.toContainText("Validation failed");
    await expect(page.locator("#history-table-container tbody tr")).toHaveCount(1);
});

test("snapshot scoring switches and degraded forecasts preserve null versus zero", async ({ page }) => {
    await localAPI(page);
    await page.goto("/#predictions");
    const qb = page.locator('[data-player-id="fixture-QB"]');
    await expect(qb.locator(".col-actual")).toHaveText("30.0");
    await page.locator("#scoring-filter").getByRole("button", { name: "Standard", exact: true }).click();
    await expect(qb.locator(".col-actual")).toHaveText("10.0");
    await expect(page.locator("#degraded-banner")).toContainText("TE");
    await expect(page.locator('[data-player-id="fixture-TE"] .col-pred.ridge-col')).toHaveText("--");
    await expect(page.locator('[data-player-id="fixture-K"] .col-pred.ridge-col')).toHaveText("0.0");
});

test("live predictions load once per scoring change and use the same local filters as snapshots", async ({ page }) => {
    await page.setViewportSize({ width: 1600, height: 900 });
    await localAPI(page, { snapshotStatus: 404 });
    const requests = [];
    page.on("request", (request) => {
        const url = new URL(request.url());
        if (["/api/predictions", "/api/teams", "/api/weeks"].includes(url.pathname)) requests.push(url.pathname + url.search);
    });
    await page.goto("/#predictions");
    await expect(page.locator('[data-player-id="fixture-QB"] .col-actual')).toHaveText("30.0");
    await page.locator("#team-filter").selectOption("KC");
    await page.locator("#week-filter").selectOption("1");
    await page.locator("#position-filter").getByRole("button", { name: "FLEX" }).click();
    await expect(page.locator("#predictions-body > tr")).toHaveCount(3);
    await page.locator("#predictions-head .col-actual").click();
    await expect(page.locator("#predictions-body .col-pos")).toHaveText(["RB", "WR", "TE"]);
    await page.locator("#position-filter").getByRole("button", { name: "All" }).click();
    await page.locator("#scoring-filter").getByRole("button", { name: "Half PPR", exact: true }).click();
    await expect(page.locator('[data-player-id="fixture-QB"] .col-actual')).toHaveText("20.0");
    expect(requests).toEqual(["/api/predictions?scoring=ppr", "/api/predictions?scoring=half_ppr"]);
});

test("malformed snapshot cannot silently show an empty scoring format", async ({ page }) => {
    const snapshot = structuredClone(fixtures.snapshot);
    delete snapshot.scoring.standard;
    await localAPI(page, { snapshot });
    await page.goto("/#predictions");
    await page.locator("#scoring-filter").getByRole("button", { name: "Standard", exact: true }).click();
    await expect(page.locator('[data-player-id="fixture-QB"] .col-actual')).toHaveText("10.0");
});

test("player detail follows the selected scoring and renders the actual chart", async ({ page }) => {
    await localAPI(page);
    await page.goto("/#predictions");
    await page.locator("#scoring-filter").getByRole("button", { name: "Standard", exact: true }).click();
    await page.locator('[data-player-id="fixture-QB"] .col-actual').click();
    await expect(page.locator("#modal-name")).toHaveText("Fixture QB");
    await expect(page.locator("#modal-avg")).toHaveText("10.0");
    await expect(page.locator("#player-chart")).toBeVisible();
});

test("live player cards preserve the current team and identify backtest stats", async ({ page }) => {
    await localAPI(page);
    const live = { ...fixtures.snapshot.scoring.ppr.find(p => p.position === "QB"), team: "ARI" };
    await page.route("**/api/upcoming_week", route => route.fulfill({ json: {
        available: true, week_label: "Week 16 · 2026", scoring: { ppr: [live] },
        generated_at: new Date().toISOString(),
        gameday: { started_teams: ["IND", "CIN"], all_started: false },
        data_quality: { status: "degraded", issues: [{ message: "Inactive lists are due for ARI." }] },
        sources: { experts: { espn: { coverage: { ppr: { QB: { observed: 1, expected: 2 } } } } } },
    } }));
    await page.goto("/");
    await expect(page.locator("#homepage-banner")).toContainText("kickoff");
    await expect(page.locator(".degraded-banner")).toContainText("Inactive lists are due for ARI.");
    await page.getByText("Expert coverage at publication").click();
    await expect(page.locator("details.homepage-banner")).toContainText("ESPN · QB 1/2");
    await page.locator("#homepage-body .col-player").click();
    await expect(page.locator("#modal-pos-team")).toHaveText("QB - ARI");
    await expect(page.locator(".modal-stats")).toContainText("2025 Avg");
    await expect(page.locator(".modal-stats")).toContainText("2025 Total");
});

test("game-day notes show pending conditions, eligibility and safe sources on mobile", async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    await localAPI(page);
    const weather = {
        source: "weather", kind: "pending", team: "DAL", game_id: "dal",
        message: "JAX at DAL has no roof decision yet. Projections use weather defaults.",
        source_url: "https://attstadium.com/events/game/",
    };
    const kicker = {
        source: "kicker_role", team: "KC", message: "KC lists Tucker first. Both kickers remain eligible.",
        source_url: "https://www.chiefs.com/team/depth-chart", retrieved_at: new Date().toISOString(),
    };
    await page.route("**/api/upcoming_week", route => route.fulfill({ json: {
        available: true, week_label: "Week 16 · 2026", generated_at: new Date().toISOString(),
        scoring: fixtures.snapshot.scoring, source_status: { weather: [{ game_id: "dal", weather: "unavailable" }] },
        data_quality: { status: "degraded", issues: [weather], notes: [
            kicker, { source: "contracts", message: "First-year signings are deferred." },
            { source: "kicker_role", team: "NYG", message: "NYG lineup pending.", source_url: "javascript:alert(1)", retrieved_at: kicker.retrieved_at },
        ] },
    } }));
    await page.goto("/");
    const banner = page.locator("#homepage-banner");
    await expect(banner).toContainText(weather.message);
    await expect(banner).toContainText(kicker.message);
    await expect(banner).not.toContainText("estimated weather");
    await expect(page.locator(".degraded-banner")).toHaveCount(0);
    await expect(banner.getByRole("link", { name: "attstadium.com" })).toHaveAttribute("href", weather.source_url);
    await expect(banner.getByRole("link", { name: "chiefs.com" })).toHaveAttribute("href", kicker.source_url);
    await expect(banner.locator("p").filter({ hasText: "NYG lineup" }).locator("a")).toHaveCount(0);
    await banner.getByText("Contract cutoff at publication").click();
    await expect(banner.getByText("First-year signings are deferred.")).toBeVisible();
    expect(await banner.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
});

test("a slate past kickoff is explained while awaiting the next refresh", async ({ page }) => {
    await localAPI(page);
    await page.route("**/api/upcoming_week", route => route.fulfill({ json: {
        available: true, week_label: "Week 16 · 2026", scoring: { ppr: [] },
        generated_at: new Date().toISOString(), gameday: { all_started: true },
    } }));
    await page.goto("/");
    await expect(page.locator("#homepage-body")).toContainText("reached kickoff");
    await expect(page.getByRole("button", { name: "Refresh" })).toBeEnabled();
});

test("kickoff removes a selected team without hiding the remaining slate", async ({ page }) => {
    await page.setViewportSize({ width: 1800, height: 960 });
    await localAPI(page);
    const qb = fixtures.snapshot.scoring.ppr.find(p => p.position === "QB");
    let rows = [qb, { ...qb, player_id: "other", team: "CIN" }];
    await page.route("**/api/upcoming_week", route => route.fulfill({ json: {
        available: true, week_label: "Week 16 · 2026", scoring: { ppr: rows },
        generated_at: new Date().toISOString(),
    } }));
    await page.goto("/");
    await page.locator("#homepage-team-filter").selectOption("CIN");
    await expect(page.locator("#homepage-body tr[data-player-id]")).toHaveCount(1);
    rows = [qb];
    await page.getByRole("button", { name: "Refresh" }).click();
    await expect(page.locator("#homepage-team-filter")).toHaveValue("ALL");
    await expect(page.locator('#homepage-body [data-player-id="fixture-QB"]')).toBeVisible();
});

test("offline kickoff expires chart guidance, clears the last kicker filter and expires the slate", async ({ page }) => {
    await page.setViewportSize({ width: 1800, height: 960 });
    await localAPI(page);
    const generated = "2026-12-26T21:29:45Z";
    await page.clock.install({ time: new Date("2026-12-26T21:28:45Z") });
    await page.clock.pauseAt(new Date(generated));
    const player = (position, team) => ({ ...fixtures.snapshot.scoring.ppr.find(p => p.position === position), team });
    let offline = false;
    await page.route("**/api/upcoming_week", route => offline ? route.abort() : route.fulfill({ json: {
        available: true, week_label: "Week 16 · 2026", generated_at: generated,
        positions: ["K", "QB"], scoring: { ppr: [player("K", "CIN"), player("QB", "DAL")] },
        data_quality: { status: "complete", issues: [], notes: [
            { source: "kicker_role", team: "CIN", message: "CIN lists Smith first at kicker.",
                retrieved_at: "2026-12-26T17:29:55.000000+00:00", source_url: "https://www.bengals.com/team/depth-chart" },
        ] },
        games: [
            { home_team: "CIN", away_team: "IND", kickoff: "2026-12-26T21:30Z" },
            { home_team: "DAL", away_team: "NYG", kickoff: "2026-12-26T21:30:10Z" },
        ],
    } }));
    await page.goto("/");
    const kicker = page.locator("#homepage-position-filter").getByRole("button", { name: "K", exact: true });
    await kicker.click();
    offline = true;
    await page.getByRole("button", { name: "Refresh" }).click();
    await expect(page.locator(".degraded-banner")).toContainText("Showing the last available projections");
    await expect(page.locator("#homepage-banner")).toContainText("CIN lists Smith first at kicker.");
    await expect(page.getByRole("link", { name: "bengals.com" })).toBeVisible();
    await expect(page.locator('#homepage-body [data-player-id="fixture-K"]')).toBeVisible();
    await page.clock.fastForward(11000);
    await expect(page.locator("#homepage-banner")).not.toContainText("Smith");
    await expect(page.getByRole("link", { name: "bengals.com" })).toHaveCount(0);
    await expect(page.locator(".degraded-banner")).toContainText("Multiple kickers are eligible for CIN. The starting role is uncertain.");
    await expect(page.locator('#homepage-body [data-player-id="fixture-K"]')).toBeVisible();
    await page.clock.fastForward(4000);
    await expect(kicker).toBeDisabled();
    await expect(page.locator(".degraded-banner")).not.toContainText("Multiple kickers");
    await expect(page.locator('#homepage-body [data-player-id="fixture-K"]')).toHaveCount(0);
    await expect(page.locator('#homepage-body [data-player-id="fixture-QB"]')).toBeVisible();
    await page.clock.fastForward(10000);
    await expect(page.locator("#homepage-body")).toContainText("reached kickoff");
    await expect(page.locator("#homepage-count")).toHaveText("0 players");
});

test("live kicker projections show the matched RotoWire score and missing teams", async ({ page }) => {
    await localAPI(page);
    const kicker = fixtures.snapshot.scoring.ppr.find(p => p.position === "K");
    await page.route("**/api/upcoming_week", route => route.fulfill({ json: {
        available: true, week_label: "Week 16 · 2026", positions: ["K"],
        scoring: { ppr: [{ ...kicker, rotowire_pred: 8.2 },
            { ...kicker, player_id: "other", team: "CIN", rotowire_pred: null }] },
        generated_at: new Date().toISOString(),
        sources: { experts: { rotowire: { coverage: { ppr: {
            K: { status: "partial", observed: 1, expected: 2, missing_teams: ["CIN"] },
        } } } } },
    } }));
    await page.goto("/");
    await page.locator("#homepage-position-filter").getByRole("button", { name: "K", exact: true }).click();
    await expect(page.locator('#homepage-body [data-player-id="fixture-K"] .rotowire-col')).toHaveText("8.2");
    await page.getByText("Expert coverage at publication").click();
    await expect(page.locator("details.homepage-banner")).toContainText("RotoWire · K 1/2 (missing CIN)");
});

test("server failures in player detail remain errors", async ({ page }) => {
    await localAPI(page, { playerStatus: 500 });
    await page.goto("/#predictions");
    await page.locator('[data-player-id="fixture-QB"] .col-actual').click();
    await expect(page.locator("#modal-name")).toHaveText("Error loading player");
    await expect(page.locator("#modal-note")).not.toContainText("No prior-season");
});

test("comparison displays shared components, cohorts, ESPN and partial reference", async ({ page }) => {
    await localAPI(page);
    await page.goto("/#comparison");
    await expect(page.locator("#comparison-contract")).toContainText("same regular-season player-weeks");
    await expect(page.locator("#comparison-contract")).toContainText("NFL.com does not supply matching field-goal yardage");
    await expect(page.locator("#view-comparison")).toContainText(comparison.cohort_definitions.weekly_reference_top24);
    await expect(page.locator("#comparison-weekly-top24")).toContainText("partial reference");
    const allTable = page.locator("table").filter({ has: page.locator("#comparison-all-body") });
    await expect(allTable.getByRole("columnheader", { name: "ESPN" })).toBeVisible();
    // NFL.com offense is excluded server-side, so its all-dash column is not rendered.
    await expect(allTable.getByRole("columnheader", { name: "NFL.com" })).toHaveCount(0);
    await expect(page.locator("#comparison-contract")).toContainText("reproduces RotoWire");
    // Headline cohort and the paired-interval verdict per row. The verdict names
    // the served model; the best-of-four gap is a context line beneath it.
    await expect(page.locator("#comparison-depth-starters tr")).toHaveCount(6);
    await expect(page.locator("#comparison-all-body")).toContainText("Models ahead · Attention NN − best expert");
    await expect(page.locator("#comparison-all-body .comparison-gap-context").first()).toContainText("best of four − best expert");
    // Only the served model's cell is highlighted, never the whole model group.
    const qbRow = page.locator("#comparison-all-body tr").first();
    const toggle = page.locator("#comparison-metric-toggle");
    await expect(toggle.locator(".active")).toHaveText("RMSE");
    await expect(qbRow.locator(".comparison-gap").first()).toContainText("RMSE");
    await expect(qbRow.locator(".comparison-best")).toHaveCount(1);
    await expect(qbRow.locator("td").nth(3)).toHaveClass(/comparison-best/); // Attention NN column
    // WR: Ridge (exact) wins best of four, but the served LightGBM loses to both
    // experts, so the row is decided for the experts and RotoWire's cell is the one highlighted.
    const wrRow = page.locator("#comparison-all-body tr").nth(2);
    await expect(wrRow).toContainText("Experts ahead · LightGBM − best expert +4.00");
    await expect(wrRow.locator(".comparison-gap-context")).toContainText("· models ahead");
    await expect(wrRow.locator(".comparison-best")).toHaveCount(1);
    await expect(wrRow.locator("td").nth(5)).toHaveClass(/comparison-best/); // RotoWire column
    // Hindsight cohorts (season leaders, expert reference) carry no verdict.
    await expect(page.locator("#comparison-top12-body .comparison-gap")).toHaveCount(0);
    await expect(page.locator("#comparison-top30-body .comparison-gap")).toHaveCount(0);
    await expect(page.locator("#comparison-weekly-top24 .comparison-gap")).toHaveCount(0);
    await expect(page.locator("#comparison-notes")).toContainText("Backtest inputs.");
    await expect(page.locator("#comparison-notes")).toContainText("QB: Attention NN");
    await toggle.getByRole("button", { name: "MAE" }).click();
    await expect(qbRow.locator(".comparison-gap").first()).toContainText("MAE");
    await expect(qbRow.locator("td").nth(3)).toHaveClass(/comparison-best/);
});

test("a snapshot without a served-model block gets no verdict and no highlight", async ({ page }) => {
    await localAPI(page);
    const response = structuredClone(comparison);
    delete response.served_model;
    for (const cohort of Object.values(response.coverage)) {
        for (const cell of Object.values(cohort)) {
            delete cell.uncertainty?.served_model;
            // A pre-rule snapshot graded hindsight cohorts too; the client must still show no verdict there.
            if (cell.uncertainty?.status === "not_applicable") cell.uncertainty = structuredClone(response.coverage.all.QB.uncertainty);
        }
    }
    await page.route("**/api/comparison", (route) => route.fulfill({
        contentType: "application/json",
        headers: { "X-FFP-Contract-Version": "1.0" },
        body: JSON.stringify(response),
    }));
    await page.goto("/#comparison");
    await expect(page.locator("#comparison-all-body")).toContainText("No served-model verdict in this snapshot");
    await expect(page.locator("#comparison-all-body .comparison-gap-context").first()).toContainText("best of four − best expert");
    await expect(page.locator("#comparison-all-body")).not.toContainText("Models ahead");
    await expect(page.locator("#view-comparison .comparison-best")).toHaveCount(0);
    await expect(page.locator("#comparison-top12-body .comparison-gap")).toHaveCount(0);
    await expect(page.locator("#comparison-weekly-top24 .comparison-gap")).toHaveCount(0);
    await expect(page.locator("#comparison-notes")).toContainText("predates the served-model verdict");
});

test("a served model with no graded forecasts yields no verdict rather than best of four", async ({ page }) => {
    await localAPI(page);
    const response = structuredClone(comparison);
    response.coverage.all.QB.uncertainty.served_model = { status: "unavailable", reason: "served_model_not_graded", model: "attn_nn" };
    await page.route("**/api/comparison", (route) => route.fulfill({
        contentType: "application/json",
        headers: { "X-FFP-Contract-Version": "1.0" },
        body: JSON.stringify(response),
    }));
    await page.goto("/#comparison");
    const qbRow = page.locator("#comparison-all-body tr").first();
    await expect(qbRow).toContainText("No verdict · Attention NN not graded on these rows");
    await expect(qbRow).not.toContainText("Models ahead");
    await expect(qbRow.locator(".comparison-best")).toHaveCount(0);
});

test("loaded comparison omits unavailable optional tables without staying in loading state", async ({ page }) => {
    await localAPI(page);
    const response = structuredClone(comparison);
    delete response.subsets.weekly_reference_top24;
    delete response.weekly_ranking;
    let release;
    const pending = new Promise((resolve) => { release = resolve; });
    await page.route("**/api/comparison", async (route) => {
        await pending;
        await route.fulfill({
            contentType: "application/json",
            headers: { "X-FFP-Contract-Version": "1.0" },
            body: JSON.stringify(response),
        });
    });
    await page.goto("/#comparison");
    for (const id of ["comparison-weekly-top24", "comparison-weekly-capture"]) {
        await expect(page.locator(`#${id}`)).toContainText("Loading comparison");
    }
    release();
    for (const id of ["comparison-weekly-top24", "comparison-weekly-capture"]) {
        await expect(page.locator(`#${id} .arch-loading`)).toHaveCount(0);
        await expect(page.locator(`#${id} tr`)).toHaveCount(6);
        await expect(page.locator(`#${id} .comparison-empty`)).not.toHaveCount(0);
    }
    await expect(page.locator("#comparison-all-body tr")).toHaveCount(6);
    await expect(page.locator("#comparison-depth-starters tr")).toHaveCount(6);
    await expect(page.locator("#comparison-weekly-consensus")).toHaveCount(0);
});

test("a statistical tie highlights no cell", async ({ page }) => {
    await localAPI(page);
    const response = structuredClone(comparison);
    for (const cohort of Object.values(response.coverage)) {
        for (const cell of Object.values(cohort)) {
            if (cell.uncertainty?.status === "available") {
                cell.uncertainty.winner = "tie";
                if (cell.uncertainty.served_model) cell.uncertainty.served_model.winner = "tie";
            }
        }
    }
    await page.route("**/api/comparison", (route) => route.fulfill({
        contentType: "application/json",
        headers: { "X-FFP-Contract-Version": "1.0" },
        body: JSON.stringify(response),
    }));
    await page.goto("/#comparison");
    await expect(page.locator("#comparison-all-body")).toContainText("≈ tie");
    await expect(page.locator("#view-comparison .comparison-best")).toHaveCount(0);
});

for (const [experts, names] of [
    [["espn"], "ESPN"],
    [["nflcom", "rotowire"], "NFL.com and RotoWire"],
    [["nflcom", "rotowire", "custom"], "NFL.com, RotoWire and custom"],
]) {
    test(`timeline renders the supplied expert names: ${names}`, async ({ page }) => {
        await localAPI(page);
        const models = ["ridge", "nn", "attn_nn", "lgbm"];
        const sources = [...models, ...experts];
        await page.route("**/api/timeline?*", (route) => route.fulfill({
            contentType: "application/json",
            headers: { "X-FFP-Contract-Version": "1.0" },
            body: JSON.stringify({
                schema_version: 2, season: 2025, positions: ["QB"], experts, sources,
                model_labels: { ridge: "Ridge", nn: "Neural Net", attn_nn: "Attention NN", lgbm: "LightGBM", nflcom: "NFL.com", rotowire: "RotoWire", espn: "ESPN" },
                weekly: [], releases: [], scoring_components: { QB: ["passing_yards"] }, excluded_sources: {},
                summary: {
                    n: 24, cohort_n: 24, actual_n: 24, evaluated_weeks: 1, total_weeks: 1,
                    source_n: Object.fromEntries(sources.map((source) => [source, 24])),
                    models: Object.fromEntries(models.map((model) => [model, { mae: 2, beat_experts: 1, evaluated_weeks: 1 }])),
                },
            }),
        }));
        await page.goto("/#timeline");
        await expect(page.locator("#view-timeline")).toContainText(`${names} · 24 common player-weeks`);
        await expect(page.locator("#view-timeline")).toContainText("This report only includes MAE.");
        await expect(page.locator(".timeline-track-card")).toContainText("Ridge · MAE");
        await expect(page.locator(".timeline-track-card")).toContainText(`Beat ${experts.length > 1 ? "every expert" : names}: 1 / 1 weeks`);
        if (experts.includes("custom")) await expect(page.locator("#view-timeline")).toContainText("custom 24");
    });
}

test("unsupported contract versions surface a failure instead of fabricated rows", async ({ page }) => {
    await localAPI(page, { version: "2.0" });
    await page.goto("/#predictions");
    await expect(page.locator("#predictions-body")).toContainText("Failed to load predictions");
    await expect(page.locator('[data-player-id="fixture-QB"]')).toHaveCount(0);
});

test("architecture displays the served bundle recipe and labels fallback positions", async ({ page }) => {
    await localAPI(page);
    await page.goto("/#model-architecture");
    const row = page.locator("#arch-config-table tbody tr").filter({ has: page.locator(".arch-pos-cell", { hasText: /^QB$/ }) });
    await expect(row).toContainText("Served nn bundle");
    await expect(row).toContainText("[7]");
    await expect(row).toContainText("2.0e-3");
    await expect(page.locator("#arch-config-table")).toContainText("Configured fallback");
    const accordion = page.locator(".arch-accordion").filter({ has: page.locator(".arch-pos-label", { hasText: /^QB$/ }) });
    await accordion.locator("summary").click();
    await expect(accordion).toContainText("fixture_input");
    await expect(accordion).toContainText("Recorded nn bundle");
});

test("history deltas skip missing runs and details follow the selected metric", async ({ page }) => {
    await localAPI(page);
    const rows = [3, null, 1].map((mae, index) => ({
        run_id: String(index),
        ridge: [{ position: "QB", mae, rmse: index === 0 ? 4 : null,
            per_target: { passing_yards: 10 }, per_target_rmse: { passing_yards: 15 } }],
    }));
    await page.route("**/api/benchmark_history", route => route.fulfill({
        json: { rows, target_units: { passing_yards: "yds" } },
    }));
    await page.goto("/#history");
    const latest = page.locator("#history-body > tr").first();
    await expect(page.locator("#history-metric-toggle .active")).toHaveText("RMSE");
    await expect(latest.locator(".history-pill-record")).toContainText("4.00");
    await page.getByRole("button", { name: "MAE" }).click();
    await expect(latest.locator(".history-pill-regress")).toHaveAttribute("title", "+2.00 vs prev run");
    await expect(page.locator("#history-body .history-pill-record")).toContainText("1.00");
    await page.locator("#history-detailed-toggle").check();
    await latest.click();
    await expect(page.locator(".history-detail-row")).toContainText("10.00 yds");
    await page.getByRole("button", { name: "RMSE" }).click();
    await expect(page.locator(".history-detail-row")).toHaveCount(0);
    await expect(latest.locator(".history-pill-record")).toContainText("4.00");
    await latest.click();
    await expect(page.locator(".history-detail-row")).toContainText("15.00 yds");
    await page.locator("#history-group-by-model-toggle").check();
    await expect(latest).toContainText("QB 4.00");
});

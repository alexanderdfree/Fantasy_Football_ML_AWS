import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";

const fixtures = JSON.parse(readFileSync(new URL("../../../../ios/Tests/Fixtures/client_contract.json", import.meta.url)));
const comparison = JSON.parse(readFileSync(new URL("../../../../ios/Tests/Fixtures/comparison_current.json", import.meta.url)));
const playerName = "Marquez Valdes-Scantling";
const longFeature = "prior_season_mean_total_fantasy_points_exp";
const wikiPath = "docs/archive/design_weather_and_odds.md";
const models = ["ridge", "nn", "attn_nn", "lgbm"];
const modelLabels = { ridge: "Ridge", nn: "Neural Net", attn_nn: "Attention NN", lgbm: "LightGBM", espn: "ESPN" };

function trackerFixture(scoring) {
    // One exact QB forecast and one WR miss. Only the WR's error changes with scoring.
    const miss = { ppr: 6, half_ppr: 5, standard: 4 }[scoring];
    const expert = errors => {
        const n = errors.length;
        const mean = values => values.reduce((a, b) => a + b, 0) / n;
        return {
            n, projected: n, rmse: n ? Math.sqrt(mean(errors.map(e => e ** 2))) : null,
            mae: n ? mean(errors.map(Math.abs)) : null, bias: n ? mean(errors) : null,
        };
    };
    const stats = (n, projected, mae = null, rmse = mae, espn = [], sleeper = []) => ({
        n, projected, models: Object.fromEntries(models.map(m => [m, { mae, rmse, bias: mae }])),
        experts: { espn: expert(espn), sleeper: expert(sleeper), nflcom: expert([]) },
    });
    const counts = (espn, sleeper) => ({
        espn: { n: espn, projected: espn }, sleeper: { n: sleeper, projected: sleeper }, nflcom: { n: 0, projected: 0 },
    });
    const none = stats(0, 0);
    const empty = { ALL: none, QB: none, RB: none, WR: none, TE: none, K: none, DST: none };
    const wrError = -miss - 2;
    const graded = {
        ...empty, ALL: stats(2, 2, miss / 2, miss / Math.SQRT2, [0, wrError], [0]),
        QB: stats(1, 1, 0, 0, [0], [0]), WR: stats(1, 1, miss, miss, [wrError]),
    };
    // This game's official ESPN result arrived before the model's observed stats.
    const pending = stats(0, 1, null, null, [3]);
    const game = {
        game_id: "2026_01_BUF_KC", away_team: "BUF", home_team: "KC", completed: true,
        kickoff: "2026-09-13T17:00:00Z", published_at: "2026-09-13T16:45:00Z", generated_at: "2026-09-13T16:42:00Z",
        revision: "abcdef0", sha256: "a".repeat(64), status: "graded", n: 2, projected: 2, experts: counts(2, 1),
    };
    return {
        schema_version: 1, season: 2026, as_of: "2026-09-21T12:00:00Z", scoring,
        summary: { ...graded, ALL: stats(2, 3, miss / 2, miss / Math.SQRT2, [0, wrError, 3], [0]), TE: pending },
        weeks: [
            { week: 1, by_position: graded, games: [game] },
            { week: 2, by_position: { ...empty, ALL: pending, TE: pending }, games: [
                { ...game, game_id: "2026_02_NE_MIA", away_team: "NE", home_team: "MIA",
                    kickoff: "2026-09-20T17:00:00Z", published_at: "2026-09-20T16:35:00Z", generated_at: "2026-09-20T16:30:00Z",
                    status: "pending_results", n: 0, projected: 1, experts: counts(1, 0) },
                { game_id: "2026_02_NYJ_IND", away_team: "NYJ", home_team: "IND", completed: true,
                    kickoff: "2026-09-20T17:00:00Z", published_at: null, generated_at: null,
                    revision: null, sha256: null, status: "no_publication", n: 0, projected: 0, experts: counts(0, 0) },
            ] },
        ],
    };
}

async function localAPI(page, { longWiki = false } = {}) {
    const snapshot = structuredClone(fixtures.snapshot);
    const architecture = structuredClone(fixtures.architecture);
    architecture.positions.QB.features.other = [...(architecture.positions.QB.features.other || []), longFeature];
    const wikiIndex = [{ group: "Documentation", name: "Architecture", slug: "architecture" },
        ...(longWiki ? Array.from({ length: 40 }, (_, index) => ({ group: "Guides", name: `Guide ${index + 1}`, slug: `guide-${index + 1}` })) : [])];
    const wikiProse = longWiki ? Array.from({ length: 32 }, () => "<p>Each position predicts raw NFL stats from prior games. Documentation explains the inputs, model configuration, and evaluation of completed player weeks.</p>").join("") : "";
    for (const rows of Object.values(snapshot.scoring)) {
        rows.forEach((row, index) => {
            row.team = index % 2 ? "BUF" : "KC";
            row.age = 24 + index;
            if (row.position === "WR") {
                row.name = playerName;
                row.headshot = "/mobile-headshot.svg";
            }
        });
    }
    const sources = [...models, "espn"];
    // ESPN has fewer absolute points of error, but larger misses than the models.
    const mae = Object.fromEntries(sources.map(source => [source, source === "espn" ? 1.8 : 2]));
    const rmse = Object.fromEntries(sources.map(source => [source, source === "espn" ? 3.5 : 3]));
    const sourceN = Object.fromEntries(sources.map(source => [source, 24]));
    const historyRows = Array.from({ length: 12 }, (_, index) => ({
        run_id: `mobile-${index}`, timestamp: `2026-09-${String(18 - index).padStart(2, "0")}T12:00:00`,
        git_hash: `abcdef${index}`, positions: ["QB"], total_elapsed_sec: 120,
        ...Object.fromEntries(models.map(model => [model, [{ position: "QB", mae: 2, rmse: 3 }]])),
    }));

    // The committed bundle, vendored charts, CSS, and every API reply stay local.
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin !== "http://127.0.0.1:4173") return route.abort();
        if (url.pathname === "/mobile-headshot.svg") {
            return route.fulfill({ contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg" width="88" height="88"><circle cx="44" cy="44" r="40" fill="#3d8bff"/></svg>' });
        }
        if (!url.pathname.startsWith("/api/")) return route.continue();
        const scoring = url.searchParams.get("scoring") || "ppr";
        const metric = url.searchParams.get("metric");
        const scores = metric === "rmse" ? rmse : mae;
        let body = {};
        if (url.pathname === "/api/snapshot") body = snapshot;
        else if (url.pathname === "/api/predictions") body = { ...fixtures.predictions[scoring], players: snapshot.scoring[scoring] };
        else if (url.pathname === "/api/upcoming_week") body = {
            available: true, week_label: "2026 Week 7", positions: ["QB", "RB", "WR", "TE", "K", "DST"],
            scoring: snapshot.scoring, generated_at: new Date().toISOString(),
        };
        else if (url.pathname === "/api/comparison") body = comparison;
        else if (url.pathname === "/api/season_accuracy") body = trackerFixture(scoring);
        else if (url.pathname === "/api/model_architecture") body = architecture;
        else if (url.pathname === "/api/metrics") body = Object.fromEntries(
            ["Ridge Regression", "Neural Network", "Attention NN", "LightGBM"].map(label => [label, {
                overall: { mae: 2, rmse: 3, r2: 0.7 }, by_position: [{ position: "QB", rmse: 3, mae: 2, r2: 0.7 }],
            }]),
        );
        else if (url.pathname === "/api/weekly_accuracy") body = {
            weeks: [1], ridge_rmse: [3], nn_rmse: [3], attn_nn_rmse: [3], lgbm_rmse: [3],
            ridge_mae: [2], nn_mae: [2], attn_nn_mae: [2], lgbm_mae: [2],
        };
        else if (url.pathname === "/api/position_details") body = { QB: {
            label: "Quarterback", n_features: 10, n_samples_test: 24,
            targets: [{ key: "passing_yards", label: "Passing yards", formula: "yards / 25" }],
            target_metrics: {
                passing_yards: { unit: "yds", ridge_rmse: 37, ridge_mae: 28, nn_mae: 29 },
                total: { ridge_rmse: 3, ridge_mae: 2 },
            },
            architecture: { backbone: [128, 64], head_hidden: 16 }, specific_features: ["passing_yards"],
        } };
        else if (url.pathname === "/api/benchmark_history") body = { repo_slug: "owner/repo", rows: historyRows };
        else if (url.pathname === "/api/timeline") body = {
            schema_version: 2, season: 2025, metric, positions: ["QB"], experts: ["espn"], sources, model_labels: modelLabels,
            scoring_components: { QB: ["passing_yards"] }, excluded_sources: {},
            releases: [
                { version: "v2026.09.18", date: "2026-09-18", family: "attn_nn", model: "Attention NN",
                    title: "Updated game history for receivers", summary: "Revised the per-game inputs for wide receivers and tight ends.",
                    rmse: 5.20, prev_rmse: 5.44, mae: 4.12, r2: 0.31, prev_mae: 4.25, pr: 201 },
                { version: "v2026.09.01", date: "2026-09-01", family: "ridge", model: "Ridge",
                    title: "First kicker baseline", summary: "Added a linear model for kicker projections.",
                    mae: 3.25, r2: -0.021, prev_mae: null, pr: 200 },
            ],
            weekly: [{ week: 1, n: 24, cohort_n: 24, actual_n: 24, source_n: sourceN, rmse, mae,
                edges: Object.fromEntries(models.map(model => [model, scores.espn - scores[model]])) }],
            summary: { n: 24, cohort_n: 24, actual_n: 24, source_n: sourceN, evaluated_weeks: 1, total_weeks: 1,
                models: Object.fromEntries(models.map(model => [model, {
                    rmse: rmse[model], mae: mae[model], beat_experts: Number(scores[model] < scores.espn), evaluated_weeks: 1,
                }])) },
        };
        else if (url.pathname === "/api/wiki/index") body = wikiIndex;
        else if (url.pathname === "/api/wiki/architecture") body = { html: `<h1>Architecture</h1><p>Mobile documentation fixture.</p><ul><li><a id="mobile-prose-link" href="${wikiPath}">${wikiPath}</a></li><li><code id="mobile-inline-code">${wikiPath}</code></li></ul><pre><code>${"wide_code_column ".repeat(20)}</code></pre>${wikiProse}` };
        else if (longWiki && url.pathname.startsWith("/api/wiki/")) {
            const document = wikiIndex.find(item => item.slug === url.pathname.split("/").pop());
            body = { html: `<h1>${document.name}</h1>${wikiProse}` };
        }
        else if (url.pathname.startsWith("/api/player/")) body = { ...fixtures.player[scoring], name: playerName, headshot: "/mobile-headshot.svg" };
        return route.fulfill({ contentType: "application/json", headers: { "X-FFP-Contract-Version": "1.0" }, body: JSON.stringify(body) });
    });
}

async function fitsHorizontally(locator, width) {
    const box = await locator.boundingBox();
    expect(box).not.toBeNull();
    expect(box.x).toBeGreaterThanOrEqual(-1);
    expect(box.x + box.width).toBeLessThanOrEqual(width + 1);
}

async function documentFits(page) {
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
}

// Let the page change while the fixture response is still in flight.
async function holdAPI(page, endpoint) {
    const requests = [];
    let release;
    const pending = new Promise((resolve) => { release = resolve; });
    await page.route(url => url.pathname === endpoint, async route => {
        requests.push(route.request());
        await pending;
        await route.fallback();
    });
    return { requests, release };
}

for (const width of [320, 375, 390, 768, 820, 1024, 1440]) {
    test(`dashboard controls and populated views fit ${width}px`, async ({ page }) => {
        await page.setViewportSize({ width, height: 900 });
        await localAPI(page);
        await page.goto("/?mobile-layout=predictions#predictions");
        await expect(page.locator("#predictions-body > tr")).toHaveCount(6);
        await documentFits(page);
        if (width <= 390) expect((await page.locator(".header").boundingBox()).height).toBeLessThan(170);

        const positions = page.locator("#position-filter");
        for (const label of ["All", "QB", "RB", "WR", "TE", "FLEX", "K", "DST"]) {
            const button = positions.getByRole("button", { name: label, exact: true });
            await expect(button).toBeInViewport();
            await fitsHorizontally(button, width);
        }
        await positions.getByRole("button", { name: "DST", exact: true }).click();
        await expect(page.locator("#predictions-body > tr")).toHaveCount(1);
        await expect(page.locator("#predictions-body .col-pos")).toHaveText("DST");
        await positions.getByRole("button", { name: "FLEX", exact: true }).click();
        await expect(page.locator("#predictions-body > tr")).toHaveCount(3);
        await positions.getByRole("button", { name: "All", exact: true }).click();

        const liveRow = page.locator(".filters-row:not(.filters-row--measure)");
        await fitsHorizontally(liveRow.locator(".meta-badge"), width);
        const columns = page.locator("#column-filter-button");
        const filters = liveRow.getByRole("button", { name: /^Filters/ });
        await fitsHorizontally(columns, width);
        await fitsHorizontally(filters, width);
        await columns.click();
        let panel = liveRow.locator(".dropdown-panel");
        await fitsHorizontally(panel, width);
        await panel.getByText("Team", { exact: true }).click();
        await expect(page.locator("#predictions-head .col-team")).toHaveCount(0);
        await panel.getByText("Team", { exact: true }).click();
        await expect(page.locator("#predictions-head .col-team")).toHaveCount(1);
        await columns.click();

        await filters.click();
        panel = liveRow.locator(".dropdown-panel");
        await fitsHorizontally(panel, width);
        if (await panel.getByRole("checkbox", { name: "Team", exact: true }).isChecked()) {
            await panel.getByText("Team", { exact: true }).click();
            await expect(page.locator("#team-filter")).toHaveCount(0);
        }
        await panel.getByText("Team", { exact: true }).click();
        await filters.click();
        await page.locator("#team-filter").selectOption("BUF");
        await expect(page.locator("#predictions-body > tr")).toHaveCount(3);
        await documentFits(page);

        const table = page.locator(".table-container").first();
        await fitsHorizontally(table, width);
        if (width <= 820) {
            expect(await table.evaluate(el => {
                el.scrollLeft = el.scrollWidth;
                return el.scrollWidth > el.clientWidth && el.scrollLeft > 0;
            })).toBe(true);
            await documentFits(page);
        }

        // Distinct queries force document navigation; hash-only goto does not remount App.
        for (const [view, ready] of [
            ["homepage", "#homepage-body > tr"], ["model-performance", "#pos-model-detail .pos-model-card"],
            ["season-accuracy", "#season-week-1 button"],
            ["comparison", "#comparison-all-body > tr"], ["model-architecture", "#arch-config-table tbody tr"],
            ["wiki", "#wiki-content h1"], ["history", "#history-body > tr"], ["timeline", "#timeline-table tbody tr"],
            ["model-guide", "#view-model-guide"], ["releases", ".release-card"],
        ]) {
            await page.goto(`/?mobile-layout=${view}#${view}`);
            await expect(page.locator(ready).first()).toBeVisible();
            if (view === "season-accuracy") {
                await page.locator(ready).click();
                await expect(page.locator("#season-games-1")).toContainText("BUF at KC");
            }
            if (view === "model-architecture") {
                const accordion = page.locator(".arch-accordion").filter({ has: page.locator(".arch-pos-label", { hasText: /^QB$/ }) });
                await accordion.locator("summary").click();
                const chip = accordion.locator(".feature-chip").filter({ hasText: longFeature });
                await chip.scrollIntoViewIfNeeded();
                await expect(chip).toBeInViewport({ ratio: 1 });
                await fitsHorizontally(chip, width);
                expect(await chip.evaluate(el => {
                    const chip = el.getBoundingClientRect();
                    const body = el.closest(".arch-accordion-body").getBoundingClientRect();
                    return chip.left >= body.left && chip.right <= body.right && el.scrollWidth <= el.clientWidth;
                })).toBe(true);
            }
            if (view === "wiki") {
                await fitsHorizontally(page.locator("#mobile-prose-link"), width);
                await fitsHorizontally(page.locator("#mobile-inline-code"), width);
                const codeBlock = page.locator("#wiki-content pre");
                await fitsHorizontally(codeBlock, width);
                expect(await codeBlock.evaluate(el => {
                    el.scrollLeft = el.scrollWidth;
                    return el.scrollWidth > el.clientWidth && el.scrollLeft > 0;
                })).toBe(true);
            }
            await documentFits(page);
        }
    });
}

test("tablet Wiki sidebar links remain clickable as the header changes height", async ({ page }) => {
    await page.setViewportSize({ width: 1024, height: 700 });
    await localAPI(page, { longWiki: true });
    await page.goto("/#wiki");
    await expect(page.locator("#wiki-content h1")).toHaveText("Architecture");
    // The wiki no longer needs player controls. Simulate a tall header on the tablet
    // to keep exercising the ResizeObserver and sticky sidebar after a resize.
    await page.addStyleTag({ content: "@media (max-width: 1024px) { .header { min-height: 120px; } }" });
    const sidebar = page.locator("#wiki-sidebar");
    await page.evaluate(() => window.scrollTo(0, 350));
    expect(await page.evaluate(() => window.scrollY)).toBeGreaterThan(0);
    await sidebar.evaluate(el => {
        const link = el.querySelectorAll(".wiki-sidebar-link")[20];
        el.scrollTop += link.getBoundingClientRect().top - el.getBoundingClientRect().top - 8;
    });
    expect(await sidebar.evaluate(el => el.scrollTop)).toBeGreaterThan(0);
    const firstVisible = await sidebar.evaluate(el => {
        const bounds = el.getBoundingClientRect();
        const link = [...el.querySelectorAll(".wiki-sidebar-link")].find(candidate => {
            const rect = candidate.getBoundingClientRect();
            return rect.top >= bounds.top && rect.bottom <= bounds.bottom;
        });
        const rect = link.getBoundingClientRect();
        return { name: link.textContent, slug: link.dataset.slug, top: rect.top, x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    const header = await page.locator(".header").boundingBox();
    expect(firstVisible.top).toBeGreaterThanOrEqual(header.y + header.height);
    // Click its current screen position; locator.click() could scroll away an occlusion.
    await page.mouse.click(firstVisible.x, firstVisible.y);
    await expect(page.locator("#wiki-content h1")).toHaveText(firstVisible.name);
    await expect(sidebar.locator(`[data-slug="${firstVisible.slug}"]`)).toHaveClass(/active/);
    const gap = (await sidebar.boundingBox()).y - header.y - header.height;
    await page.setViewportSize({ width: 1440, height: 700 });
    await expect.poll(async () => {
        const resizedHeader = await page.locator(".header").boundingBox();
        const resizedSidebar = await sidebar.boundingBox();
        const resizedGap = resizedSidebar.y - resizedHeader.y - resizedHeader.height;
        return resizedHeader.height < header.height && Math.abs(resizedGap - gap) < 1;
    }).toBe(true);
});

test("mobile navigation follows deep links, Back and Forward without moving the page", async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 650 });
    await localAPI(page);
    await page.goto("/?mobile-nav=1#history");
    await expect(page.locator("#history-body > tr")).toHaveCount(12);
    const open = page.getByRole("button", { name: "Open navigation" });
    const menu = page.getByRole("dialog", { name: "Dashboard pages" });
    const current = menu.locator('a[aria-current="page"]');
    await open.click();
    await expect(current).toHaveText("Training runs");
    await fitsHorizontally(current, 375);
    await page.keyboard.press("Escape");
    await expect(menu).toBeHidden();
    await expect(open).toBeFocused();

    // Set this before pushState: scroll restoration belongs to each history entry.
    await page.evaluate(() => { history.scrollRestoration = "manual"; });
    await open.click();
    await menu.getByRole("link", { name: "Weekly accuracy" }).click();
    await expect(menu).toBeHidden();
    await expect(page).toHaveURL("/?mobile-nav=1#timeline");
    await expect(page.locator("#timeline-table tbody tr")).toHaveCount(1);
    await page.evaluate(() => window.scrollTo(0, 250));
    const scrollY = await page.evaluate(() => window.scrollY);
    expect(scrollY).toBeGreaterThan(0);
    await page.goBack();
    await expect(page.locator("#history-body > tr")).toHaveCount(12);
    expect(await page.evaluate(() => window.scrollY)).toBe(scrollY);
    await open.click();
    await expect(current).toHaveText("Training runs");
    await page.goForward();
    await expect(menu).toBeHidden();
    await expect(page.getByRole("heading", { name: "Weekly accuracy" })).toBeVisible();
    await open.click();
    await expect(current).toHaveText("Weekly accuracy");
});

test("desktop navigation groups pages by task and preserves player controls across reports", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await localAPI(page);
    await page.goto("/");
    const nav = page.getByRole("navigation", { name: "Main navigation" });
    for (const [group, titles] of [
        ["Players", ["Upcoming projections", "Past results"]],
        ["Accuracy", ["2026 season tracker", "Model accuracy", "Models vs experts", "Weekly accuracy"]],
        ["Models", ["Model guide", "Model architecture"]],
        ["Project", ["Training runs", "Release notes", "Project wiki"]],
    ]) {
        await expect(nav.getByRole("group", { name: group, exact: true }).getByRole("link")).toHaveText(titles);
    }
    const search = page.getByRole("textbox", { name: "Search players" });
    const scoring = page.locator("#scoring-filter");
    await search.fill(playerName);
    await scoring.getByRole("button", { name: "Standard" }).click();
    await expect(page.locator("#homepage-body tr[data-player-id]")).toHaveCount(1);
    await nav.getByRole("link", { name: "Models vs experts" }).click();
    await expect(search).toBeHidden();
    await expect(scoring).toBeHidden();
    await expect(page.locator(".page-heading")).toContainText("Full PPR");
    await nav.getByRole("link", { name: "Past results" }).click();
    await expect(search).toHaveValue(playerName);
    await expect(page.locator("#predictions-body .col-actual")).toHaveText("12.0");
    await page.getByRole("main").getByRole("link", { name: "Model guide" }).click();
    await expect(page).toHaveURL("/#model-guide");
    await expect(nav.locator('a[aria-current="page"]')).toHaveText("Model guide");
});

test("wide desktops keep dashboard content within its reading width", async ({ page }) => {
    await page.setViewportSize({ width: 1920, height: 1080 });
    await page.goto("/#model-guide");
    await expect(page.getByRole("main")).toHaveCSS("width", "1400px");
});

test("a snapshot started on Upcoming projections survives a visit to the guide", async ({ page }) => {
    await localAPI(page);
    const { requests, release } = await holdAPI(page, "/api/snapshot");
    await page.goto("/");
    await expect.poll(() => requests.length).toBe(1);
    const main = page.getByRole("main");
    await main.getByRole("link", { name: "Model guide" }).click();
    await expect(page.locator("#view-model-guide")).toBeVisible();
    release();
    await (await requests[0].response()).finished();
    await page.getByRole("navigation").getByRole("link", { name: "Past results" }).click();
    await expect(page.locator("#predictions-body > tr")).toHaveCount(6);
    expect(requests).toHaveLength(1);
});

test("the model guide works without player data and links back to the matching reports", async ({ page }) => {
    const requests = [];
    page.on("request", (request) => {
        if (new URL(request.url()).pathname.startsWith("/api/")) requests.push(request.url());
    });
    await localAPI(page);
    await page.goto("/#model-guide");
    const main = page.getByRole("main");
    await expect(page).toHaveTitle("Model guide · Fantasy Football Predictor");
    await expect(main.locator("article span")).toHaveText(["Ridge", "NN", "Attn NN", "LGBM"]);
    await expect(main.locator("article h3")).toHaveText(["Ridge regression", "Neural network", "Attention neural network", "LightGBM"]);
    const totals = main.locator(".scoring-example dd");
    await expect(totals).toHaveText([/^6\.0/, /^8\.5/, /^11\.0/]);
    await main.getByRole("slider", { name: "Catches" }).press("ArrowRight");
    await expect(totals).toHaveText([/^6\.0/, /^9\.0/, /^12\.0/]);
    await main.getByText("Which model determines the default ranking?").click();
    const ranking = main.locator(".guide-rankings");
    await expect(ranking.locator("dt")).toHaveText(["QB", "RB", "WR", "TE", "K", "DST"]);
    await expect(ranking.locator("dd")).toHaveText([
        "Attn NN → LGBM → NN", "LGBM → Attn NN → NN", "LGBM → Attn NN → NN",
        "Attn NN → LGBM → NN", "Ridge → Attn NN → LGBM → NN", "Attn NN → LGBM → NN",
    ]);
    await main.getByText("How do I read Err", { exact: false }).click();
    expect(requests).toEqual([]);
    await main.getByRole("link", { name: "Past results" }).click();
    await expect(page).toHaveURL("/#predictions");
    await expect(page.locator("#page-title")).toBeFocused();
    await expect(page.locator("#predictions-body > tr")).toHaveCount(6);
    await page.goBack();
    await expect(page.locator("#page-title")).toHaveText("Model guide");
    await main.getByRole("link", { name: "Model architecture" }).click();
    await expect(page.locator("#arch-config-table")).toContainText("Served nn bundle");
});

test("short screens reveal the selected page and preserve wiki bookmarks", async ({ page }) => {
    await localAPI(page);
    await page.setViewportSize({ width: 1280, height: 450 });
    await page.goto("/#wiki:architecture:mobile-prose-link");
    const active = page.getByRole("navigation").getByRole("link", { name: "Project wiki" });
    await expect(active).toHaveAttribute("aria-current", "page");
    await expect(active).toBeInViewport({ ratio: 1 });
    await expect(page.locator("#wiki-content h1")).toHaveText("Architecture");
    await expect(page).toHaveURL("/#wiki:architecture:mobile-prose-link");
    await page.setViewportSize({ width: 320, height: 450 });
    await page.getByRole("button", { name: "Open navigation" }).click();
    await expect(active).toBeFocused();
    await expect(active).toBeInViewport({ ratio: 1 });
    await page.getByRole("link", { name: "Upcoming projections" }).click();
    await expect(page).toHaveURL("/");
    await expect(page.locator("#homepage-body > tr")).toHaveCount(6);
});

test("season tracking preserves real zeroes, publication gaps and scoring changes", async ({ page }) => {
    await localAPI(page);
    await page.goto("/#season-accuracy");
    const ridge = page.locator('#season-summary [data-model="ridge"] .season-value');
    const positions = page.locator("#season-position-filter");
    await expect(page.locator("#season-metric-filter .active")).toHaveText("RMSE");
    await expect(ridge).toHaveText("4.24");
    await expect(page.locator("#season-summary")).toContainText("2 / 3 player-weeks");
    await expect(page.locator("#season-chart")).toBeVisible();
    await page.locator("#season-week-1 button").click();
    await expect(page.locator("#season-games-1")).toContainText("16:45");
    await expect(page.locator("#season-games-1 code")).toHaveAttribute("title", `SHA-256 ${"a".repeat(64)}`);
    await page.locator("#season-week-2 button").click();
    await expect(page.locator("#season-games-2")).toContainText("Awaiting results");
    await expect(page.locator("#season-games-2")).toContainText("No pregame forecast");
    await expect(page.locator("#season-week-2")).not.toContainText("0.00");
    await page.locator("#season-metric-filter").getByRole("button", { name: "MAE" }).click();
    await expect(ridge).toHaveText("3.00");
    await positions.getByRole("button", { name: "QB" }).click();
    await expect(ridge).toHaveText("0.00");
    await positions.getByRole("button", { name: "TE" }).click();
    await expect(page.locator("#view-season-accuracy")).toContainText("No graded player-weeks");
    await expect(page.locator("#season-chart")).toHaveCount(0);
    await positions.getByRole("button", { name: "WR" }).click();
    await expect(ridge).toHaveText("6.00");
    await page.locator("#scoring-filter").getByRole("button", { name: "Standard" }).click();
    await expect(ridge).toHaveText("4.00");
});

test("season expert filters use each provider's own scoring, chart, games and coverage", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 720 });
    await localAPI(page);
    await page.goto("/#season-accuracy");
    const sources = page.getByRole("group", { name: "Forecast source" });
    const positions = page.locator("#season-position-filter");
    const metric = page.locator("#season-metric-filter");
    const summary = page.locator("#season-summary");
    const value = summary.locator(".season-value");
    const chart = () => page.evaluate(() => window.Chart.getChart("season-chart")?.data.datasets.map(s => s.data));
    await positions.getByRole("button", { name: "K", exact: true }).click();
    await sources.getByRole("button", { name: "ESPN" }).click();
    await expect(positions.locator(".active")).toHaveText("All");
    await expect(positions.locator("button")).toHaveText(["All", "QB", "RB", "WR", "TE"]);
    await expect(value).toHaveText("4.93");
    await expect(summary).toContainText("Bias -1.67");
    await expect(summary).toContainText("3 / 3 player-weeks");
    await expect(summary).toContainText("2 / 3 completed games");
    await expect(page.locator("#season-week-1")).toContainText("5.66");
    await page.locator("#season-week-2 button").click();
    await expect(page.locator("#season-games-2")).toContainText("Graded");
    await expect(page.locator("#season-games-2")).toContainText("1 / 1");
    await expect(page.locator("#season-games-2")).toContainText("16:35");
    await expect(page.locator("#season-games-2")).not.toContainText("Awaiting results");
    await metric.getByRole("button", { name: "MAE" }).click();
    await expect(value).toHaveText("3.67");
    await expect.poll(chart).toEqual([[4, 3]]);
    await sources.getByRole("button", { name: "Sleeper (RotoWire)" }).click();
    await expect(value).toHaveText("0.00");
    await expect(summary).toContainText("1 / 1 player-weeks");
    await expect(summary).toContainText("1 / 3 completed games");
    await expect(page.locator("#season-games-2")).toContainText("No eligible projection");
    await expect(page.locator("#season-week-2")).not.toContainText("0.00");
    await expect.poll(chart).toEqual([[0, null]]);
    await documentFits(page);
    await sources.getByRole("button", { name: "NFL.com" }).click();
    await expect(page.locator(".season-unavailable")).toContainText("NFL.com accuracy is unavailable");
    await expect(page.locator(".season-unavailable a")).toHaveAttribute(
        "href", "https://espnpressroom.com/feature/nfl-fantasy-is-moving-to-espn-fantasy-your-questions-answered/",
    );
    await expect(page.locator("#season-summary, #season-weeks, #season-chart")).toHaveCount(0);
    await sources.getByRole("button", { name: "ESPN" }).click();
    await positions.getByRole("button", { name: "WR" }).click();
    await expect(value).toHaveText("8.00");
    await page.locator("#scoring-filter").getByRole("button", { name: "Standard" }).click();
    await expect(value).toHaveText("6.00");
    await sources.getByRole("button", { name: "Models" }).click();
    await expect(positions.getByRole("button", { name: "DST" })).toBeVisible();
    await expect(value).toHaveCount(4);
});

test("model-only 2026 reports keep expert results unavailable", async ({ page }) => {
    await localAPI(page);
    const body = JSON.stringify(trackerFixture("ppr"), (key, value) => key === "experts" ? undefined : value);
    await page.route("**/api/season_accuracy?*", route => route.fulfill({ contentType: "application/json", body }));
    await page.goto("/#season-accuracy");
    await expect(page.locator("#season-week-1")).toBeVisible();
    for (const name of ["ESPN", "Sleeper (RotoWire)"]) {
        await page.locator("#season-source-filter").getByRole("button", { name }).click();
        await expect(page.locator(".season-unavailable")).toContainText(`${name} accuracy is unavailable`);
        await expect(page.locator("#season-summary, #season-weeks, #season-chart")).toHaveCount(0);
    }
});

test("the tracker flags a failed refresh and drops old grades if the selected report is invalid", async ({ page }) => {
    await localAPI(page);
    const late = trackerFixture("standard");
    const game = late.weeks[0].games[0];
    game.published_at = game.kickoff;
    await page.route("**/api/season_accuracy?*", route => route.fulfill({
        json: { ...trackerFixture("ppr"), refresh_failed: true },
    }), { times: 1 });
    await page.goto("/#season-accuracy");
    await expect(page.locator("#season-week-1")).toBeVisible();
    await expect(page.getByText(/Could not refresh the tracker/)).toBeVisible();
    for (const [label, response] of [
        ["Half PPR", { status: 503 }],
        ["Standard", { json: late }],
        ["Full PPR", { json: trackerFixture("standard") }],
    ]) {
        await page.route("**/api/season_accuracy?*", route => route.fulfill(response), { times: 1 });
        await Promise.all([
            page.waitForResponse("**/api/season_accuracy?*"),
            page.locator("#scoring-filter").getByRole("button", { name: label }).click(),
        ]);
        await expect(page.getByRole("alert")).toContainText("2026 season accuracy is unavailable");
        await expect(page.locator("#season-week-1")).toHaveCount(0);
    }
});

test("weekly records, edges and errors follow the requested metric", async ({ page }) => {
    await localAPI(page);
    const metrics = [];
    page.on("request", request => {
        const url = new URL(request.url());
        if (url.pathname === "/api/timeline") metrics.push(url.searchParams.get("metric"));
    });
    await page.goto("/#timeline");
    const record = page.locator(".timeline-track-card .stat-block").first();
    const cell = page.locator("#timeline-table tbody .col-pred").first();
    const toggle = page.locator("#timeline-metric-toggle");
    await expect(toggle.locator(".active")).toHaveText("RMSE");
    await expect(record).toContainText("Ridge · RMSE");
    await expect(record).toContainText("Beat ESPN: 1 / 1 weeks");
    await expect(cell).toHaveText("3.00");
    await expect(cell).toHaveAttribute("title", "RMSE edge vs experts 0.500");
    await toggle.getByRole("button", { name: "MAE" }).click();
    await expect(record).toContainText("Ridge · MAE");
    await expect(record).toContainText("Beat ESPN: 0 / 1 weeks");
    await expect(cell).toHaveText("2.00");
    await expect(cell).toHaveAttribute("title", "MAE edge vs experts -0.200");
    await toggle.getByRole("button", { name: "RMSE" }).click();
    await expect(cell).toHaveText("3.00");
    expect(metrics).toEqual(["rmse", "mae"]);
});

test("release notes share a pending weekly accuracy request", async ({ page }) => {
    await localAPI(page);
    const { requests, release } = await holdAPI(page, "/api/timeline");
    await page.goto("/#timeline");
    await expect.poll(() => requests.length).toBe(1);
    await page.getByRole("main").getByRole("link", { name: "Release notes" }).click();
    await expect(page.locator("#view-releases")).toBeVisible();
    release();
    await expect(page.locator(".release-card")).toHaveCount(2);
    expect(requests).toHaveLength(1);
});

test("release notes reuse filtered weekly data and offer separate model filters", async ({ page }) => {
    await localAPI(page);
    const queries = [];
    page.on("request", (request) => {
        const url = new URL(request.url());
        if (url.pathname === "/api/timeline") queries.push([url.searchParams.get("group"), url.searchParams.get("scoring")]);
    });
    await page.goto("/#timeline");
    await expect(page.locator("#timeline-table tbody tr")).toHaveCount(1);
    await page.getByRole("button", { name: "D/ST" }).click();
    await expect(page.locator("#timeline-table tbody tr")).toHaveCount(1);
    await page.getByRole("button", { name: "Standard" }).click();
    await expect(page.locator("#timeline-table tbody tr")).toHaveCount(1);
    await expect(page.locator(".release-card")).toHaveCount(0);
    await page.getByRole("main").getByRole("link", { name: "Release notes" }).click();
    await expect(page).toHaveURL("/#releases");
    await expect(page.locator("#timeline-table")).toHaveCount(0);
    const releases = page.locator(".release-card");
    await expect(releases).toHaveCount(2);
    expect(queries).toEqual([["offense", "ppr"], ["dst", "ppr"], ["dst", "standard"]]);
    await expect(releases.first().locator(".release-metric-label").first()).toHaveText("RMSE");
    await expect(releases.first()).toContainText("+0.24");
    await expect(releases.last()).not.toContainText("RMSE");
    await expect(releases.last()).toContainText("MAE");
    const family = page.getByRole("group", { name: "Model family" });
    await family.getByRole("button", { name: "Attention NN" }).click();
    await expect(releases).toHaveCount(1);
    await expect(releases).toContainText("Updated game history for receivers");
    await expect(releases).toContainText("+0.13");
    await family.getByRole("button", { name: "All" }).click();
    await expect(releases).toHaveCount(2);
});

test("phone header controls and long-name player detail remain usable", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 700 });
    await localAPI(page);
    await page.goto("/#predictions");
    await expect(page.locator("#predictions-body > tr")).toHaveCount(6);
    await page.locator("#search-input").fill(playerName);
    await expect(page.locator("#predictions-body > tr")).toHaveCount(1);
    await page.locator("#scoring-filter").getByRole("button", { name: "Standard", exact: true }).click();
    await expect(page.locator("#predictions-body .col-actual")).toHaveText("12.0");
    await page.locator("#theme-toggle").click();
    await expect(page.locator("#theme-toggle")).toHaveAttribute("aria-pressed", "true");
    await page.locator("#predictions-body .col-player").click();
    const modal = page.locator("#player-modal .modal-content");
    await expect(page.locator("#modal-name")).toHaveText(playerName);
    await expect(page.locator("#modal-headshot")).toBeVisible();
    await expect(page.locator("#player-chart")).toBeInViewport();
    for (const locator of [modal, page.locator("#modal-name"), page.locator("#modal-close"), page.locator("#player-chart")]) {
        await fitsHorizontally(locator, 320);
    }
    expect(await modal.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
    await page.locator("#modal-close").click();
    await expect(page.locator("#player-modal")).toHaveCount(0);
    await documentFits(page);
});

test("wiki navigation ignores a stale response and retries a failed page", async ({ page }) => {
    await localAPI(page, { longWiki: true });
    const { requests, release } = await holdAPI(page, "/api/wiki/guide-1");
    await page.goto("/#wiki");
    const heading = page.locator("#wiki-content h1");
    const sidebar = page.locator("#wiki-sidebar");
    await expect(heading).toHaveText("Architecture");
    await sidebar.getByText("Guide 1", { exact: true }).click();
    await expect.poll(() => requests.length).toBe(1);
    await sidebar.getByText("Architecture").click();
    await expect(heading).toHaveText("Architecture");
    release();
    await (await requests[0].response()).finished();
    await expect(page).toHaveURL("/#wiki:architecture");
    await expect(heading).toHaveText("Architecture");

    await page.route("**/api/wiki/guide-2", route => route.fulfill({ status: 503 }), { times: 1 });
    const link = sidebar.getByText("Guide 2", { exact: true });
    await link.click();
    await expect(page.locator("#wiki-content")).toContainText("Failed to load");
    await expect(page).toHaveURL("/#wiki:architecture");
    await link.click();
    await expect(heading).toHaveText("Guide 2");
    await expect(page).toHaveURL("/#wiki:guide-2");
});

test("model accuracy switches the target table and both error charts together", async ({ page }) => {
    await localAPI(page);
    await page.goto("/#model-performance");
    await expect(page.locator("#ridge-metrics .metric-label")).toHaveText(["RMSE", "MAE", "R²"]);
    const table = page.locator("#pos-model-detail table");
    const toggle = page.locator("#perf-metric-toggle");
    const chartValues = metric => page.evaluate(key => ["weekly", "position"].map(kind =>
        window.Chart.getChart(`${kind}-${key}-chart`)?.data.datasets[0].data[0]), metric);
    await expect(toggle.locator(".active")).toHaveText("RMSE");
    await expect(table).toContainText("Ridge RMSE");
    await expect(page.locator("#pos-model-detail")).toContainText("Some results only include MAE.");
    await expect(table.locator("tbody .tm-val").first()).toHaveText("37.00 yds");
    await expect(table.locator("tbody .tm-val").nth(1)).toHaveText("--");
    await expect(table.locator(".tm-total-row .tm-val").first()).toHaveText("3.00");
    await expect.poll(() => chartValues("rmse")).toEqual([3, 3]);
    await toggle.getByRole("button", { name: "MAE" }).click();
    await expect(table).toContainText("Ridge MAE");
    await expect(table.locator("tbody .tm-val").first()).toHaveText("28.00 yds");
    await expect(table.locator("tbody .tm-val").nth(1)).toHaveText("29.00 yds");
    await expect(table.locator(".tm-total-row .tm-val").first()).toHaveText("2.00");
    await expect.poll(() => chartValues("mae")).toEqual([2, 2]);
});

test("weekly accuracy skips malformed series on browsers without replaceAll", async ({ page }) => {
    await localAPI(page);
    await page.addInitScript(() => { delete String.prototype.replaceAll; });
    await page.route("**/api/weekly_accuracy?*", route => route.fulfill({
        json: { weeks: [1], ridge_rmse: "n/a", nn_rmse: [3], attn_nn_rmse: [null] },
    }));
    await page.goto("/#model-performance");
    await expect(page.locator("#attn-nn-rmse")).toHaveText("3.000");
    await expect.poll(() => page.evaluate(() =>
        window.Chart.getChart("weekly-rmse-chart")?.data.datasets.map(d => d.label)
    )).toEqual(["Neural Net RMSE"]);
});

test("an empty report shows an error and can be retried", async ({ page }) => {
    await localAPI(page);
    await page.route("**/api/model_architecture", route => route.fulfill({
        contentType: "application/json", body: "null",
    }), { times: 1 });
    await page.goto("/#model-architecture");
    await expect(page.locator("#view-model-architecture .arch-error")).toContainText("Failed to load");
    await page.goto("/#predictions");
    await expect(page.locator("#predictions-body tr").first()).toBeVisible();
    await page.goto("/#model-architecture");
    await expect(page.locator("#arch-config-table tbody tr").first()).toBeVisible();
});

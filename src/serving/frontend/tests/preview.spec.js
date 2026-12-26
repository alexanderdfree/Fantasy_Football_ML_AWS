import { test, expect } from "@playwright/test";
import { readFile, writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import { buildPreview } from "../preview/build.mjs";

const template = new URL("../../templates/index.html", import.meta.url);

test("the portable file preserves the original bytes and order of its assets", async () => {
    const html = buildPreview();
    const assets = [
        "../../static/css/style.css",
        "../../static/js/vendor/chart.umd.min.js",
        "samples.js",
        "../../static/js/app.js",
    ];
    const urls = [...html.matchAll(/(?:src|href)="data:([^;]+);base64,([^"]+)"/g)];
    expect(urls).toHaveLength(assets.length);
    for (const [index, file] of assets.entries()) {
        const [, mime, payload] = urls[index];
        expect(mime).toBe(file.endsWith(".css") ? "text/css" : "text/javascript");
        const original = await readFile(new URL(`../preview/${file}`, import.meta.url));
        expect(Buffer.from(payload, "base64").equals(original), file).toBe(true);
    }
});

async function watchOffline(page) {
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route(/^https?:/, route => {
        errors.push(route.request().url());
        return route.abort();
    });
    return errors;
}

test("opening the template from disk loads the guide and preserves deep links on mobile", async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    const errors = await watchOffline(page);
    await page.goto(template.href);
    await expect(page.getByText(/Offline preview/i).first()).toBeVisible();
    await expect(page.locator(".model-card")).toHaveCount(4);
    await page.getByRole("button", { name: "Open navigation" }).click();
    await expect(page.getByRole("dialog", { name: "Dashboard pages" })).toBeVisible();
    await page.keyboard.press("Escape");
    await page.goto(new URL("#predictions", template).href);
    await expect(page).toHaveURL(new URL("../preview/index.html#predictions", import.meta.url).href);
    await expect(page.locator("#predictions-body tr[data-player-id]").first()).toBeVisible();
    expect(errors).toEqual([]);
});

test("the standalone file works away from the checkout without sibling assets or a server", async ({ page }, testInfo) => {
    const output = testInfo.outputPath("Dashboard-Preview.html");
    await writeFile(output, await buildPreview());
    const errors = await watchOffline(page);
    page.on("request", request => {
        if (request.url().startsWith("file:") && !request.isNavigationRequest()) errors.push(request.url());
    });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(pathToFileURL(output).href);
    await expect(page.getByText(/Offline preview/i).first()).toBeVisible();
    await page.getByRole("slider", { name: "Catches" }).press("ArrowRight");
    await expect(page.locator(".scoring-example dd").last()).toContainText("12.0");

    const nav = page.getByRole("navigation", { name: "Main navigation" });
    for (const [name, ready] of [
        ["Upcoming projections", "#homepage-body tr[data-player-id]"],
        ["Past results", "#predictions-body tr[data-player-id]"],
        ["2026 season tracker", "#season-week-1"],
        ["Model accuracy", "#pos-model-detail .pos-model-card"],
        ["Models vs experts", "#comparison-all-body tr"],
        ["Weekly accuracy", "#timeline-table tbody tr"],
        ["Model architecture", "#arch-config-table tbody tr"],
        ["Training runs", "#history-body tr"],
        ["Release notes", ".release-card"],
        ["Project wiki", "#wiki-content h1"],
        ["Model guide", ".model-card"],
    ]) {
        await nav.getByRole("link", { name, exact: true }).click();
        await expect(page.locator(ready).first()).toBeVisible();
        if (name === "Upcoming projections") {
            await expect(nav.getByRole("link", { name })).toHaveAttribute("href", "#homepage");
            await expect(page).toHaveURL(pathToFileURL(output).href + "#homepage");
            await page.locator("#theme-toggle").click();
            await page.reload();
            await expect(page.locator(ready).first()).toBeVisible();
            await expect(page.locator("#theme-toggle")).toHaveAttribute("aria-pressed", "true");
        }
        if (name === "Model accuracy") {
            // R² across all 24 sample player-weeks varies with reception scoring.
            await expect(page.locator("#ridge-r2")).toHaveText("0.774");
            await page.getByRole("button", { name: "Standard" }).click();
            await expect(page.locator("#ridge-r2")).toHaveText("0.766");
        }
        if (name === "2026 season tracker") {
            await page.locator("#season-week-1 button").click();
            await expect(page.locator("#season-games-1")).toContainText("West at East");
            for (const name of ["ESPN", "Sleeper (RotoWire)"]) {
                await page.locator("#season-source-filter").getByRole("button", { name }).click();
                await expect(page.locator("#season-summary")).toContainText("16 / 16 player-weeks");
                await expect(page.locator("#season-summary .season-value")).toHaveCount(1);
                await expect(page.locator("#season-games-1")).toContainText("4 / 4");
            }
            await expect(page.locator(".preview-banner")).toContainText("Sample data only");
        }
        if (name === "Past results") {
            await page.locator("#predictions-body .col-player").first().click();
            await expect(page.locator("#player-chart")).toBeVisible();
            await page.locator("#modal-close").click();
        }
    }
    expect(errors).toEqual([]);
});

test("the HTTP dashboard reads the upcoming week API without preview mode", async ({ page }) => {
    await page.route("**/api/snapshot", route => route.fulfill({
        json: { weeks: [], scoring: { ppr: [], half_ppr: [], standard: [] } },
    }));
    await page.route("**/api/upcoming_week", route => route.fulfill({
        json: { available: false, reason: "offseason" },
    }));
    await page.goto("/");
    await expect(page.locator("#homepage-body")).toContainText("No upcoming games scheduled");
    await expect(page.getByText(/Offline preview/i)).toHaveCount(0);
});

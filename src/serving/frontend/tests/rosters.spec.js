import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";

const directory = JSON.parse(readFileSync(new URL("../../../../ios/Tests/Fixtures/rosters.json", import.meta.url)));

test("roster navigation stays hidden while disabled", async ({ page }) => {
    await page.goto("/#model-guide");
    await expect(page.getByRole("heading", { name: "Model guide", exact: true })).toBeVisible();
    await expect(page.locator('a[href="#rosters"]')).toHaveCount(0);
});

for (const width of [390, 1366]) {
    test(`NFL roster directory supports unprojected players and failed refreshes at ${width}px`, async ({ page }) => {
        await page.setViewportSize({ width, height: 820 });
        await page.route("http://127.0.0.1:4173/", async (route) => {
            const response = await route.fetch();
            const body = (await response.text()).replace(/data-rosters="[^"]+"/, 'data-rosters="enabled"');
            return route.fulfill({ response, body });
        });
        let requests = 0;
        await page.route("**/api/rosters", (route) => {
            requests += 1;
            if (requests === 2) return route.fulfill({ json: { ...directory, stale: false } });
            if (requests === 4) return route.fulfill({ json: directory });
            return route.fulfill({ status: 503, json: { error: "Unavailable" } });
        });
        await page.goto("/#model-guide");
        if (width < 640) await page.getByRole("button", { name: "Open navigation" }).click();
        await page.getByRole("link", { name: "NFL rosters", exact: true }).click();
        await expect(page.getByText("NFL rosters are unavailable.", { exact: false })).toBeVisible();
        const refresh = page.getByRole("button", { name: "Refresh", exact: true });
        await refresh.click();
        await expect(page.getByText(/2 teams · Updated/)).toBeVisible();
        await expect(page.getByText(/1 without a verified NFL ID/)).toBeVisible();
        await expect(page.getByRole("row", { name: /Casey Lee/ })).toContainText("LB");
        const search = page.getByRole("textbox", { name: "Search players" });
        await search.fill("west");
        await expect(page.getByText("Casey Lee")).toHaveCount(0);
        await expect(page.getByRole("row", { name: /Taylor West/ })).toContainText("Out");
        await page.getByLabel("Team", { exact: true }).selectOption("LA");
        await expect(page.getByText("No players match your filters.")).toBeVisible();
        await search.clear();
        await expect(page.getByText("Casey Lee")).toBeVisible();
        await page.getByLabel("Position", { exact: true }).selectOption("LB");
        expect(requests).toBe(2);
        await refresh.click();
        await expect(page.getByText(/Refresh failed/)).toBeVisible();
        await expect(page.getByText("Casey Lee")).toBeVisible();
        await refresh.click();
        await expect(page.getByText(/rosters are out of date/)).toBeVisible();
        expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    });
}

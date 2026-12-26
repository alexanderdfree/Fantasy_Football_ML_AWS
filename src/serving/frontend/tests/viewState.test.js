import assert from "node:assert/strict";
import test from "node:test";
import { DEFAULT_FILTERS, UPCOMING_FORECASTS, SEASON_FORECASTS, filterPredictions } from "../src/lib/predictionFilters.js";
import { parseWikiHash, wikiLinkTarget } from "../src/lib/wikiLinks.js";

test("minimum points includes Ridge and only forecasts belonging to each table", () => {
    const filters = { ...DEFAULT_FILTERS, minPts: "8" };
    const kicker = { position: "K", ridge_pred: 10, nn_pred: 2, attn_nn_pred: 2, lgbm_pred: 2 };
    const exactly = { position: "K", ridge_pred: 8 };
    const espn = { espn_pred: 9 };
    const rows = [kicker, { ...kicker, ridge_pred: 7 }, exactly, { position: "K" }, espn];
    assert.deepEqual(filterPredictions(rows, filters, "", UPCOMING_FORECASTS), [kicker, exactly, espn]);
    assert.deepEqual(filterPredictions(rows, filters, "", SEASON_FORECASTS), [kicker, exactly]);
    assert.deepEqual(filterPredictions(rows, DEFAULT_FILTERS, "", SEASON_FORECASTS), rows);
});

test("player filters apply FLEX, week, age, team, class and trimmed search together", () => {
    const rookie = { position: "TE", week: 2, age: 25, team: "BUF", is_rookie: true, name: "Lee" };
    const rows = [rookie, { ...rookie, age: null }, { ...rookie, week: 1 }, { ...rookie, is_rookie: false },
        { ...rookie, position: "K" }, { ...rookie, name: "Doe" }, { ...rookie, team: "KC" }];
    const filters = { ...DEFAULT_FILTERS, position: "FLEX", week: "2", team: "BUF", age: "25_28", rookieOnly: true };
    assert.deepEqual(filterPredictions(rows, filters, " leE ", SEASON_FORECASTS), [rookie]);
});

test("local Wiki headings retain their document route while other links keep their destination", () => {
    assert.deepEqual(wikiLinkTarget("#1-context", "architecture"),
        { slug: "architecture", anchor: "1-context" });
    assert.deepEqual(wikiLinkTarget("#wiki:batch-design:overview", "architecture"),
        { slug: "batch-design", anchor: "overview" });
    assert.deepEqual(wikiLinkTarget("#wiki:batch-design", "architecture"),
        { slug: "batch-design", anchor: null });
    assert.equal(wikiLinkTarget("https://example.com/#heading", "architecture"), null);
    assert.equal(wikiLinkTarget("#", "architecture"), null);
});

test("Wiki deep-link reloads resolve encoded and literal heading IDs consistently", () => {
    const expected = { slug: "architecture", anchor: "some heading:part" };
    assert.deepEqual(wikiLinkTarget("#some%20heading%3Apart", "architecture"), expected);
    assert.deepEqual(parseWikiHash("#wiki:architecture:some%20heading:part"), expected);
    assert.deepEqual(parseWikiHash("#wiki:architecture:100%"),
        { slug: "architecture", anchor: "100%" });
});

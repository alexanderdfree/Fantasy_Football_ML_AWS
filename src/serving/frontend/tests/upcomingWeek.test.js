import assert from "node:assert/strict";
import { test } from "node:test";
import { createUpcomingWeekStore, projectionFreshnessNotice, projectionCoverageNotice, projectionNotes } from "../src/lib/upcomingWeek.js";

const NOW = Date.parse("2026-09-10T12:00:00Z");
const good = (extra = {}) => ({
    available: true, generated_at: new Date(NOW).toISOString(), scoring: { ppr: [{ name: "Player" }] },
    ...extra,
});
const response = (data, status = 200) => ({ status, ok: status < 400, json: async () => data });
const flush = () => new Promise((resolve) => setImmediate(resolve));

function setup(responses, now = () => NOW) {
    const calls = [];
    const timers = new Map();
    const windowTarget = new EventTarget();
    const documentTarget = new EventTarget();
    documentTarget.visibilityState = "visible";
    let timerId = 0;
    const store = createUpcomingWeekStore({
        fetchFn: (url, options) => {
            calls.push({ url, options });
            const next = responses.shift();
            if (next instanceof Error) throw next;
            return typeof next === "function" ? next(options) : next;
        },
        windowTarget, documentTarget, now,
        setTimer: (fn, delay) => { timers.set(++timerId, { fn, delay }); return timerId; },
        clearTimer: (id) => timers.delete(id),
    });
    const unsubscribe = store.subscribe(() => {});
    const tick = async (delay) => {
        const entry = [...timers].find(([, value]) => value.delay === delay);
        assert.ok(entry, `Expected a ${delay}ms timer`);
        timers.delete(entry[0]);
        entry[1].fn();
        await flush();
    };
    return { store, calls, timers, unsubscribe, tick, windowTarget, documentTarget };
}

test("ready results revalidate every minute and preserve original generation times", async () => {
    const first = good();
    const updated = good({ week: 2 });
    const h = setup([response(first), response(updated)]);
    await flush();
    assert.equal(h.store.getSnapshot().data, first);
    assert.equal(h.calls[0].options.cache, "no-store");
    await h.tick(60000);
    assert.equal(h.store.getSnapshot().data, updated);
    assert.equal(h.store.getSnapshot().data.generated_at, first.generated_at);
    h.unsubscribe();
    assert.equal(h.timers.size, 0);
});

test("background polling pauses while hidden and resumes immediately on return", async () => {
    const first = good();
    const updated = good({ week: 2 });
    const h = setup([response(first), response(updated)]);
    await flush();
    h.documentTarget.visibilityState = "hidden";
    h.documentTarget.dispatchEvent(new Event("visibilitychange"));
    await h.tick(60000);
    assert.equal(h.calls.length, 1);
    assert.equal(h.store.getSnapshot().data, first);
    assert.equal(h.timers.size, 0);
    h.documentTarget.visibilityState = "visible";
    h.documentTarget.dispatchEvent(new Event("visibilitychange"));
    await flush();
    assert.equal(h.calls.length, 2);
    assert.equal(h.store.getSnapshot().data, updated);
    assert.ok([...h.timers.values()].some(({ delay }) => delay === 60000));
    h.unsubscribe();
});

test("focus, visible-page return and manual refresh revalidate; hidden-page events do not", async () => {
    const h = setup(Array.from({ length: 4 }, () => response(good())));
    await flush();
    h.windowTarget.dispatchEvent(new Event("focus"));
    await flush();
    h.documentTarget.visibilityState = "hidden";
    h.documentTarget.dispatchEvent(new Event("visibilitychange"));
    await flush();
    assert.equal(h.calls.length, 2);
    h.documentTarget.visibilityState = "visible";
    h.documentTarget.dispatchEvent(new Event("visibilitychange"));
    await flush();
    await h.store.refresh();
    assert.equal(h.calls.length, 4);
    h.unsubscribe();
});

test("a cached result is displayed immediately on remount and still revalidated", async () => {
    let finish;
    const old = good({ week: 1 });
    const next = good({ week: 2 });
    const h = setup([response(old), new Promise((resolve) => { finish = resolve; })]);
    await flush();
    h.unsubscribe();
    const unsubscribe = h.store.subscribe(() => {});
    await flush();
    assert.equal(h.store.getSnapshot().data, old);
    assert.equal(h.calls.length, 2);
    assert.equal(h.store.getSnapshot().refreshing, true);
    finish(response(next));
    await flush();
    assert.equal(h.store.getSnapshot().data, next);
    unsubscribe();
});

test("warming and failed requests retry after 30 seconds and recover automatically", async () => {
    const h = setup([response({}, 503), new Error("offline"), response(good())]);
    await flush();
    assert.equal(h.store.getSnapshot().state, "warming");
    await h.tick(30000);
    assert.equal(h.store.getSnapshot().state, "error");
    await h.tick(30000);
    assert.equal(h.store.getSnapshot().state, "ready");
    assert.equal(h.store.getSnapshot().problem, null);
    h.unsubscribe();
});

test("transient errors and warming preserve last-good rows with a warning", async () => {
    const old = good();
    const h = setup([response(old), response({}, 500), response({}, 503), response(good({ week: 2 }))]);
    await flush();
    await h.store.refresh();
    assert.equal(h.store.getSnapshot().state, "ready");
    assert.equal(h.store.getSnapshot().data, old);
    assert.match(h.store.getSnapshot().problem, /Could not check/);
    await h.tick(30000);
    assert.equal(h.store.getSnapshot().data, old);
    assert.match(h.store.getSnapshot().problem, /not available yet/);
    await h.tick(30000);
    assert.equal(h.store.getSnapshot().data.week, 2);
    assert.equal(h.store.getSnapshot().problem, null);
    h.unsubscribe();
});

test("a failed refresh keeps only unstarted games in every format, through the last kickoff", async () => {
    let time = NOW;
    const rows = [{ team: "CIN", position: "K" }, { team: "IND", position: "QB" }, { team: "DAL", position: "QB" }];
    const data = good({
        positions: ["K", "QB"],
        scoring: { ppr: rows, half_ppr: rows, standard: rows },
        gameday: { started_teams: ["SEA"], missing_inactive_teams: ["DAL"], all_started: false },
        games: [
            { home_team: "CIN", away_team: "IND", kickoff: "2026-09-10T12:01Z" },
            { home_team: "DAL", away_team: "NYG", kickoff: "2026-09-10T08:01:15-04:00" },
        ],
    });
    const h = setup([response(data), new Error("offline")], () => time);
    await flush();
    time += 50000;
    await h.store.refresh();
    assert.equal(h.store.getSnapshot().data, data);
    time += 10000;
    await h.tick(10000);
    const current = h.store.getSnapshot();
    assert.equal(current.receivedAt, NOW);
    assert.match(current.problem, /Could not check/);
    for (const items of Object.values(current.data.scoring)) assert.deepEqual(items, [rows[2]]);
    assert.deepEqual(current.data.positions, ["QB"]);
    assert.deepEqual(current.data.gameday, { ...data.gameday, started_teams: ["CIN", "IND", "SEA"] });
    assert.equal(data.scoring.ppr.length, 3);
    time += 15000;
    await h.tick(15000);
    assert.equal(h.store.getSnapshot().data.gameday.all_started, true);
    assert.deepEqual(h.store.getSnapshot().data.scoring.ppr, []);
    assert.equal(h.calls.length, 2);
    h.unsubscribe();
    assert.equal(h.timers.size, 0);
});

test("resuming during a pending refresh hides started games but keeps unknown or ambiguous times", async () => {
    let time = NOW;
    const data = good({
        scoring: { ppr: ["DAL", "IND", "NYG", "CIN", "SEA"].map(team => ({ team })) },
        games: [
            { home_team: "DAL", away_team: "PHI", kickoff: "2026-09-10T12:01Z" },
            { home_team: "IND", away_team: "KC", kickoff: "2026-09-10T12:01" },
            { home_team: "NYG", away_team: "GB", kickoff: "TBD" },
            { home_team: "CIN", away_team: "NO", kickoff: "2026-09-10T12:01Z" },
            { home_team: "CIN", away_team: "LAC", kickoff: "2026-09-10T18:01Z" },
        ],
    });
    const h = setup([response(data), new Promise(() => {})], () => time);
    await flush();
    h.store.refresh();
    await flush();
    h.documentTarget.visibilityState = "hidden";
    h.documentTarget.dispatchEvent(new Event("visibilitychange"));
    time += 120000;
    h.documentTarget.visibilityState = "visible";
    h.documentTarget.dispatchEvent(new Event("visibilitychange"));
    const current = h.store.getSnapshot();
    assert.equal(h.calls.length, 2);
    assert.equal(current.refreshing, true);
    assert.equal(current.data.gameday.all_started, false);
    assert.deepEqual(current.data.scoring.ppr, data.scoring.ppr.slice(1));
    h.unsubscribe();
    assert.equal(h.timers.size, 0);
});

test("verified offseason is rechecked, and unavailable data is never labeled offseason", async () => {
    const h = setup([
        response({ available: false, reason: "offseason" }),
        response({ available: false, reason: "no_roster" }), response(good()),
    ]);
    await flush();
    assert.equal(h.store.getSnapshot().state, "offseason");
    await h.tick(60000);
    assert.equal(h.store.getSnapshot().state, "error");
    await h.tick(30000);
    assert.equal(h.store.getSnapshot().state, "ready");
    h.unsubscribe();
});

test("overlapping refresh triggers share one request and unmount ignores its late result", async () => {
    let finish;
    const h = setup([new Promise((resolve) => { finish = resolve; }), response(good({ week: 2 }))]);
    await flush();
    h.windowTarget.dispatchEvent(new Event("focus"));
    h.documentTarget.dispatchEvent(new Event("visibilitychange"));
    h.store.refresh();
    assert.equal(h.calls.length, 1);
    h.unsubscribe();
    assert.equal(h.calls[0].options.signal.aborted, true);
    h.windowTarget.dispatchEvent(new Event("focus"));
    h.documentTarget.dispatchEvent(new Event("visibilitychange"));
    await flush();
    assert.equal(h.calls.length, 1);
    const unsubscribe = h.store.subscribe(() => {});
    await flush();
    finish(response(good({ week: 1 })));
    await flush();
    assert.equal(h.store.getSnapshot().data.week, 2);
    unsubscribe();
    assert.equal(h.timers.size, 0);
});

test("a hung network request is aborted and schedules recovery", async () => {
    const h = setup([(options) => new Promise((resolve, reject) => {
        options.signal.addEventListener("abort", () => reject(new Error("timeout")));
    }), response(good())]);
    await flush();
    await h.tick(20000);
    assert.equal(h.calls[0].options.signal.aborted, true);
    assert.equal(h.store.getSnapshot().state, "error");
    await h.tick(30000);
    assert.equal(h.store.getSnapshot().state, "ready");
    h.unsubscribe();
});

test("malformed success responses are errors and do not discard last-good rows", async () => {
    const old = good();
    const h = setup([response(old), response({ error: "unknown" }), response({ available: true })]);
    await flush();
    await h.store.refresh();
    assert.equal(h.store.getSnapshot().data, old);
    assert.ok(h.store.getSnapshot().problem);
    await h.tick(30000);
    assert.equal(h.store.getSnapshot().data, old);
    assert.ok(h.store.getSnapshot().problem);
    h.unsubscribe();
});

test("freshness advances with artifact age, including legacy payloads and cached server metadata", () => {
    assert.equal(projectionFreshnessNotice(good(), NOW, NOW), null);
    assert.match(projectionFreshnessNotice(good(), NOW + 18000000, NOW + 18000000), /out of date/);
    assert.match(projectionFreshnessNotice(good({ generated_at: null }), NOW, NOW), /could not be verified/);
    assert.match(projectionFreshnessNotice(good({ generated_at: "invalid" }), NOW, NOW), /could not be verified/);
    const fresh = good({ freshness: { status: "fresh", age_seconds: 14399, max_age_seconds: 14400 } });
    assert.equal(projectionFreshnessNotice(fresh, NOW, NOW), null);
    assert.match(projectionFreshnessNotice(fresh, NOW, NOW + 2000), /out of date/);
    assert.match(projectionFreshnessNotice(good({ freshness: { status: "stale", age_seconds: 1 } }), NOW, NOW), /out of date/);
    assert.match(projectionFreshnessNotice(good({ freshness: { status: "unavailable" } }), NOW, NOW), /could not be verified/);
});

test("coverage distinguishes complete, degraded and unverified legacy artifacts", () => {
    assert.equal(projectionCoverageNotice(good({ data_quality: { status: "complete", issues: [] } })), null);
    assert.match(projectionCoverageNotice(good()), /has not been verified/);
    assert.match(projectionCoverageNotice(good({ data_quality: { status: "degraded", issues: [
        { source: "injuries", message: "Injury reports are unavailable." },
    ] } })), /Injury reports are unavailable/);
});

test("pending roof decisions stay visible once and do not mask other source gaps", () => {
    const roof = { source: "weather", kind: "pending", team: "DAL", game_id: "dal", message: "DAL roof pending." };
    const kicker = { source: "kicker_role", team: "KC", message: "Two eligible kickers.", retrieved_at: new Date(NOW).toISOString() };
    const data = good({
        source_status: { weather: [{ game_id: "dal", weather: "unavailable" }] },
        games: [{ game_id: "dal", away_team: "JAX", home_team: "DAL" }],
        data_quality: { status: "degraded", issues: [roof], notes: [kicker] },
    });
    assert.equal(projectionCoverageNotice(data), null);
    assert.deepEqual(projectionNotes(data, NOW), { notes: [roof, kicker], weatherIncomplete: false, roleWarning: null });
    data.source_status.weather.push({ game_id: "other", weather: "unavailable" });
    assert.equal(projectionNotes(data).weatherIncomplete, true);
    data.data_quality.issues.push({ source: "weather", message: "Another forecast is missing." });
    assert.match(projectionCoverageNotice(data), /Another forecast/);
    assert.doesNotMatch(projectionCoverageNotice(data), /DAL roof/);
    assert.equal(projectionNotes(data).weatherIncomplete, false);
    data.data_quality = { status: "degraded", issues: [{ ...roof, message: " " }], notes: [null] };
    assert.match(projectionCoverageNotice(data), /missing or incomplete/);
    assert.deepEqual(projectionNotes(data), { notes: [], weatherIncomplete: true, roleWarning: null });
    delete data.data_quality;
    assert.deepEqual(projectionNotes(data), { notes: [], weatherIncomplete: true, roleWarning: null });
});

test("cached kicker guidance requires a current chart observation with a timezone", () => {
    const role = { source: "kicker_role", team: "KC", message: "KC lists Tucker first.", source_url: "https://www.chiefs.com/" };
    const other = { source: "contracts", message: "First-year signings are deferred." };
    const check = retrieved_at => projectionNotes(good({
        data_quality: { notes: [{ ...role, retrieved_at }, other] },
    }), NOW);
    for (const value of ["2026-09-10T08:00:00+00:00", "2026-09-10T12:05Z"]) {
        assert.equal(check(value).notes[0].message, role.message);
        assert.equal(check(value).roleWarning, null);
    }
    for (const value of [undefined, "invalid", "2026-09-10T11:00", "2026-09-10T07:59:59Z", "2026-09-10T12:05:01Z"]) {
        assert.deepEqual(check(value).notes, [other]);
        assert.equal(check(value).roleWarning, "Multiple kickers are eligible for KC. The starting role is uncertain.");
    }
});

test("a current verified offseason is not an unverifiable projection, but old or invalid confirmations warn", () => {
    const offseason = {
        available: false, reason: "offseason", generated_at: new Date(NOW).toISOString(),
        freshness: { status: "unavailable", age_seconds: 0, max_age_seconds: 14400, reason: "offseason" },
    };
    assert.equal(projectionFreshnessNotice(offseason, NOW, NOW), null);
    assert.match(projectionFreshnessNotice(offseason, NOW, NOW + 14401000), /out of date/);
    assert.match(projectionFreshnessNotice({
        ...offseason,
        freshness: { ...offseason.freshness, age_seconds: null, reason: "missing_timestamp" },
    }, NOW, NOW), /could not be verified/);
    assert.match(projectionFreshnessNotice({
        ...offseason,
        freshness: { ...offseason.freshness, reason: "invalid_timestamp" },
    }, NOW, NOW), /could not be verified/);
});

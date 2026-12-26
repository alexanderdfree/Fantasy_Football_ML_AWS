/* Next Week (homepage) — live upcoming-week projections off /api/upcoming_week.
 * States: loading | warming (503) | offseason (available:false) | ready | error.
 * Position availability follows the artifact, including K/DST.
 *
 * Filter bar v2 (design system): auto-fit one-row bar with Position (incl.
 * FLEX), Team, Age, Class (Rookies), Min Proj. Pts, plus pinned Columns /
 * Filters menus. Age/Class appear only when the artifact rows carry `age`
 * (older artifacts degrade to the classic bar). */
import { useMemo, useState, useSyncExternalStore } from "react";
import { contract } from "../api-contract.js";
import { fmt } from "../lib/format.js";
import { upcomingWeekStore, projectionFreshnessNotice, projectionCoverageNotice } from "../lib/upcomingWeek.js";
import { DEFAULT_FILTERS, PLAYER_COLUMNS, UPCOMING_FORECASTS, filterPredictions } from "../lib/predictionFilters.js";
import { PosBadge, PlayerCell, PredictionHeader, nextSort, rowComparator } from "../components/common.jsx";
import { FilterBar } from "../components/FilterBar.jsx";
import { TeamLabel, MatchupLabel } from "../components/TeamLabel.jsx";

const COLUMNS = [
    { key: "rank", label: "#", cls: "col-rank", sort: "rank", always: true },
    ...PLAYER_COLUMNS,
    { key: "matchup", label: "Matchup", cls: "col-matchup", sort: "matchup" },
    ...UPCOMING_FORECASTS,
];

// Best-ranking model projection for a row, used for the default sort. Per-position
// head *selection* (ADR-0003-compatible — selection, not ensembling): LightGBM
// ranks RB/WR better than the attention head (beats it on lineup regret in 4/4
// rolling-origin seasons vs RotoWire — todo/expert-gap-investigation-2026-06.md §3);
// other positions keep the attention-first chain. Display columns are unaffected.
// The chain lives in the API contract (served_model_chain) so the Comparison tab
// headlines the same model this board ranks first. Field names are built once:
// this runs inside the sort comparator, twice per comparison.
const SERVED_PRED_FIELDS = Object.fromEntries(
    Object.entries(contract.served_model_chain || {}).map(([pos, chain]) => [pos, chain.map((key) => `${key}_pred`)]),
);
function upcomingProjection(p) {
    const fields = SERVED_PRED_FIELDS[p.position];
    if (!fields) return null;
    for (const field of fields) {
        const v = p[field];
        if (v != null) return v;
    }
    return null;
}

function sortValue(p, key) {
    switch (key) {
        case "rank": return upcomingProjection(p);
        case "matchup": return p.opponent || null;
        default: return p[key];
    }
}

export function NextWeekView({ scoring, search, onPlayer }) {
    const [filters, setFilters] = useState(DEFAULT_FILTERS);
    const [visibleKeys, setVisibleKeys] = useState(() => new Set(COLUMNS.filter((c) => !c.always).map((c) => c.key)));
    const { state, data, refreshing, problem, receivedAt } = useSyncExternalStore(
        upcomingWeekStore.subscribe, upcomingWeekStore.getSnapshot,
    );
    const [sort, setSort] = useState({ key: "rank", order: "desc" });
    const freshnessNotice = projectionFreshnessNotice(data, receivedAt);
    const coverageNotice = projectionCoverageNotice(data);
    const generatedAt = Date.parse(data?.generated_at);

    const onSort = (key) => setSort((s) => nextSort(s, key));

    const allRows = useMemo(() => {
        if (state !== "ready" || !data) return [];
        return (data.scoring && data.scoring[scoring]) || [];
    }, [state, data, scoring]);
    const weatherIncomplete = (data?.source_status?.weather || []).some(
        (game) => !["forecast", "indoor"].includes(game.weather),
    );

    // Publication schedules vary. Keep each expert column available only
    // when this update carries at least one forecast for it.
    const columns = useMemo(() => COLUMNS.filter((c) => (
        !c.expert || allRows.some((p) => p[c.key] != null)
    )), [allRows]);
    const visibleColumns = columns.filter((c) => (
        (c.always || visibleKeys.has(c.key))
            && (c.key !== "ridge_pred" || ["K", "DST"].includes(filters.position))
    ));
    const rows = useMemo(() => filterPredictions(allRows, filters, search, UPCOMING_FORECASTS)
        .sort(rowComparator(sort, sortValue)), [allRows, filters, search, sort]);

    const message = {
        loading: "Loading next week's projections…",
        warming: "This week's projections are not ready yet. Retrying automatically…",
        offseason: "No upcoming games scheduled — live projections resume when the next slate is posted.",
        error: "Failed to load next-week projections. Retrying automatically…",
    }[state];

    const renderCell = (col, p, i) => {
        switch (col.key) {
            case "rank": return i + 1;
            case "player": return <PlayerCell player={p} />;
            case "position": return <PosBadge position={p.position} />;
            case "team": return <TeamLabel abbr={p.team} />;
            case "matchup": return <MatchupLabel opponent={p.opponent} isHome={p.is_home} />;
            default: return fmt(p[col.key]);
        }
    };

    return (
        <section id="view-homepage" className="view active">
            <FilterBar
                filters={filters} setFilters={setFilters} rows={allRows} positions={data?.positions}
                badge={state === "ready" ? data?.week_label : null}
                columns={columns} visibleKeys={visibleKeys} onColumnsChange={setVisibleKeys}
            />

            {state === "ready" && data && (
                <div id="homepage-banner" className="homepage-banner" role="status" aria-live="polite">
                    {`${data.week_label} — projected fantasy points for unplayed games`}
                    {weatherIncomplete && " · Some kicker projections use estimated weather or roof conditions."}
                    {data.source_status?.missing_kicker_teams?.length > 0 && ` · No active kicker available for ${data.source_status.missing_kicker_teams.join(", ")}.`}
                    {data.source_status?.weather?.length > 0 && <> · Weather: <a href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo</a></>}
                </div>
            )}

            {(problem || freshnessNotice || coverageNotice) && (
                <div className="degraded-banner" role="status" aria-live="polite">
                    {problem && <div>{problem}{state === "ready" && " Showing the last available projections."}</div>}
                    {freshnessNotice && <div>{freshnessNotice}</div>}
                    {coverageNotice && <div>{coverageNotice}</div>}
                </div>
            )}

            <div className="results-info">
                <span id="homepage-count">
                    {state === "ready" ? `${rows.length.toLocaleString()} player${rows.length !== 1 ? "s" : ""}` : ""}
                </span>
                <span>
                    {" · "}
                    {Number.isFinite(generatedAt) && <>Projections generated {new Date(generatedAt).toLocaleString()} · </>}
                    <button type="button" className="pill" onClick={upcomingWeekStore.refresh} disabled={refreshing}>
                        {refreshing ? "Refreshing…" : "Refresh"}
                    </button>
                </span>
            </div>

            <div className="table-container">
                <table id="homepage-table">
                    <thead>
                        <PredictionHeader columns={visibleColumns} sort={sort} onSort={onSort} />
                    </thead>
                    <tbody id="homepage-body">
                        {state !== "ready" ? (
                            <tr><td colSpan={visibleColumns.length} className="arch-loading">{message}</td></tr>
                        ) : rows.map((p, i) => (
                            <tr
                                key={`${p.player_id}-${i}`}
                                data-player-id={p.player_id}
                                onClick={() => onPlayer(p.player_id, {
                                    name: p.name, position: p.position, team: p.team, headshot: p.headshot,
                                })}
                            >
                                {visibleColumns.map((c) => (
                                    <td key={c.key} className={c.cls}>{renderCell(c, p, i)}</td>
                                ))}
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </section>
    );
}

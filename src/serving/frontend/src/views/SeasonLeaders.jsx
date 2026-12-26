/* Season Leaders — both snapshot and live responses supply complete player-week
 * rows. Filter, sort and paginate locally. The caret loads a per-stat breakdown,
 * while clicking the row opens the player trend. */
import { useEffect, useMemo, useRef, useState } from "react";
import { fetchJSON } from "../api.js";
import { fmt, errDelta } from "../lib/format.js";
import { PosBadge, PlayerCell, DeltaCell, Pagination, PredictionHeader, nextSort, rowComparator } from "../components/common.jsx";
import { DEFAULT_FILTERS, PLAYER_COLUMNS, SEASON_FORECASTS, filterPredictions } from "../lib/predictionFilters.js";
import { FilterBar } from "../components/FilterBar.jsx";
import { TeamLabel } from "../components/TeamLabel.jsx";

const PAGE_SIZE = 50;
const COLUMN_FILTER_STORAGE_KEY = "seasonLeaderColumns";

const TABLE_COLUMNS = [
    { key: "rank", label: "#", cls: "col-rank", always: true },
    ...PLAYER_COLUMNS,
    { key: "week", label: "Wk", cls: "col-week", sort: "week" },
    { key: "actual", label: "Actual", cls: "col-actual", sort: "actual" },
    ...SEASON_FORECASTS,
    { key: "ridge_err", label: "Ridge Err", cls: "col-delta ridge-col", sort: "ridge_err" },
    { key: "nn_err", label: "NN Err", cls: "col-delta nn-col", sort: "nn_err" },
    { key: "attn_err", label: "Attn Err", cls: "col-delta attn-nn-col", sort: "attn_err" },
    { key: "lgbm_err", label: "LGBM Err", cls: "col-delta lgbm-col", sort: "lgbm_err" },
];
const TOGGLEABLE_COLUMNS = TABLE_COLUMNS.filter((c) => !c.always);
const COLUMN_KEYS = new Set(TABLE_COLUMNS.map((c) => c.key));

function loadVisibleColumnKeys() {
    try {
        const raw = localStorage.getItem(COLUMN_FILTER_STORAGE_KEY);
        const parsed = raw ? JSON.parse(raw) : null;
        if (Array.isArray(parsed)) {
            const valid = parsed.filter((k) => COLUMN_KEYS.has(k));
            if (parsed.length === 0 || valid.length) return new Set(valid);
        }
    } catch (_e) { /* storage may be disabled or stale JSON may be present */ }
    return new Set(TOGGLEABLE_COLUMNS.map((c) => c.key));
}

function saveVisibleColumnKeys(keys) {
    try {
        localStorage.setItem(COLUMN_FILTER_STORAGE_KEY, JSON.stringify([...keys]));
    } catch (_e) { /* storage may be disabled — non-fatal */ }
}

function sortValue(p, key) {
    switch (key) {
        case "ridge_err": return errDelta(p.ridge_pred, p.actual);
        case "nn_err": return errDelta(p.nn_pred, p.actual);
        case "attn_err": return errDelta(p.attn_nn_pred, p.actual);
        case "lgbm_err": return errDelta(p.lgbm_pred, p.actual);
        default: return p[key];
    }
}

function renderCell(col, p) {
    switch (col.key) {
        case "player": return <PlayerCell player={p} />;
        case "position": return <PosBadge position={p.position} />;
        case "team": return <TeamLabel abbr={p.team} />;
        case "week": return p.week;
        case "actual": return <strong>{fmt(p.actual)}</strong>;
        case "ridge_err": return <DeltaCell pred={p.ridge_pred} actual={p.actual} />;
        case "nn_err": return <DeltaCell pred={p.nn_pred} actual={p.actual} />;
        case "attn_err": return <DeltaCell pred={p.attn_nn_pred} actual={p.actual} />;
        case "lgbm_err": return <DeltaCell pred={p.lgbm_pred} actual={p.actual} />;
        default: return fmt(p[col.key]);
    }
}

/* Per-stat breakdown drill-down (lazy fetch, cached per player-week). */
const BREAKDOWN_MODELS = [
    { key: "actual", label: "Actual", cls: "" },
    { key: "ridge", label: "Ridge", cls: "ridge-col" },
    { key: "nn", label: "NN", cls: "nn-col" },
    { key: "attn_nn", label: "Attn NN", cls: "attn-nn-col" },
    { key: "lgbm", label: "LGBM", cls: "lgbm-col" },
];

function BreakdownRow({ playerId, week, colSpan }) {
    const [state, setState] = useState({ status: "loading", data: null });
    useEffect(() => {
        let cancelled = false;
        setState({ status: "loading", data: null });
        const params = new URLSearchParams({ player_id: playerId, week });
        fetchJSON(`/api/predictions/breakdown?${params}`)
            .then((data) => { if (!cancelled) setState({ status: "ready", data }); })
            .catch((e) => {
                console.error("Failed to load breakdown:", e);
                if (!cancelled) setState({ status: "error", data: null });
            });
        return () => { cancelled = true; };
    }, [playerId, week]);

    let body;
    if (state.status === "loading") {
        body = <span className="breakdown-msg">Loading…</span>;
    } else if (state.status === "error") {
        body = <span className="breakdown-msg">Failed to load breakdown.</span>;
    } else if (state.data.unavailable || !state.data.components || !state.data.components.length) {
        body = <span className="breakdown-msg">Per-stat breakdown unavailable for this snapshot.</span>;
    } else {
        body = (
            <table className="breakdown-table">
                <thead>
                    <tr>
                        <th className="bd-stat">Stat</th>
                        {BREAKDOWN_MODELS.map((m) => <th key={m.key} className={m.cls}>{m.label}</th>)}
                    </tr>
                </thead>
                <tbody>
                    {state.data.components.map((c) => (
                        <tr key={c.key}>
                            <td className="bd-stat">{c.label}</td>
                            {BREAKDOWN_MODELS.map((m) => {
                                const v = c[m.key];
                                return (
                                    <td key={m.key} className={m.cls}>
                                        {v == null ? "--" : `${fmt(v, 1)}${c.unit ? ` ${c.unit}` : ""}`}
                                    </td>
                                );
                            })}
                        </tr>
                    ))}
                </tbody>
            </table>
        );
    }
    return (
        <tr className="predictions-detail-row">
            <td colSpan={colSpan}>{body}</td>
        </tr>
    );
}

export function SeasonLeadersView({ scoring, search, snapshot, onPlayer }) {
    const [filters, setFilters] = useState(DEFAULT_FILTERS);
    const [sort, setSort] = useState({ key: "actual", order: "desc" });
    const [page, setPage] = useState(1);
    const [visibleKeys, setVisibleKeys] = useState(loadVisibleColumnKeys);
    const [expanded, setExpanded] = useState(() => new Set());
    const tableRef = useRef(null);
    const [live, setLive] = useState(null);
    const [loadError, setLoadError] = useState(false);

    useEffect(() => {
        if (snapshot !== null) return;
        let cancelled = false;
        setLoadError(false);
        fetchJSON(`/api/predictions?${new URLSearchParams({ scoring })}`)
            .then((data) => { if (!cancelled) setLive({ scoring, data }); })
            .catch((error) => {
                console.error("Failed to load predictions:", error);
                if (!cancelled) setLoadError(true);
            });
        return () => { cancelled = true; };
    }, [snapshot, scoring]);

    const response = live?.scoring === scoring ? live.data : null;
    const loading = !snapshot && !response && !loadError;
    const allPlayers = snapshot?.scoring[scoring] ?? response?.players ?? [];
    const degraded = (snapshot ?? response)?.degraded_positions ?? [];
    // Preserve the controls on a scoring change until the new rows arrive.
    const filterRows = snapshot?.scoring[scoring] ?? live?.data.players ?? [];
    const weeks = useMemo(() => snapshot?.weeks ?? [...new Set(filterRows.map((p) => p.week))].sort((a, b) => a - b),
        [snapshot, filterRows]);

    // Keep the active sort on a visible column (hiding it falls back to Actual).
    const visibleColumns = TABLE_COLUMNS.filter((c) => c.always || visibleKeys.has(c.key));
    const sortCol = TABLE_COLUMNS.find((c) => c.sort === sort.key);
    const effectiveSort = sortCol && !(sortCol.always || visibleKeys.has(sortCol.key))
        ? { key: "actual", order: "desc" }
        : sort;

    const sorted = useMemo(() => filterPredictions(allPlayers, filters, search, SEASON_FORECASTS)
        .sort(rowComparator(effectiveSort, sortValue)),
        [allPlayers, filters, search, effectiveSort.key, effectiveSort.order]);

    const totalPages = Math.ceil(sorted.length / PAGE_SIZE);
    const safePage = Math.min(page, totalPages || 1);
    const start = (safePage - 1) * PAGE_SIZE;
    const pageRows = sorted.slice(start, start + PAGE_SIZE);
    const colSpan = visibleColumns.length;

    const onSort = (key) => {
        setPage(1);
        setSort((s) => nextSort(s, key));
    };

    const toggleExpanded = (rowKey) => {
        setExpanded((prev) => {
            const next = new Set(prev);
            if (next.has(rowKey)) next.delete(rowKey);
            else next.add(rowKey);
            return next;
        });
    };

    const onPageChange = (p) => {
        setPage(p);
        if (tableRef.current) tableRef.current.scrollIntoView({ behavior: "smooth" });
    };

    return (
        <section id="view-predictions" className="view active">
            <FilterBar
                filters={filters} setFilters={setFilters} onFilterChange={() => setPage(1)}
                rows={filterRows} weeks={weeks} badge="2025 Season"
                columns={TABLE_COLUMNS} visibleKeys={visibleKeys}
                onColumnsChange={(keys) => { saveVisibleColumnKeys(keys); setVisibleKeys(keys); }}
            />

            <div className="results-info">
                <span id="results-count">
                    {`${sorted.length.toLocaleString()} player-week${sorted.length !== 1 ? "s" : ""}`}
                </span>
            </div>

            {degraded.length > 0 && (
                <div id="degraded-banner" className="degraded-banner" role="status" aria-live="polite">
                    {`Heads up: predictions unavailable for ${degraded.join(", ")}. Showing last updated data for the other positions.`}
                </div>
            )}

            <div className={`table-container${loading ? " loading" : ""}`} ref={tableRef}>
                <table id="predictions-table">
                    <thead id="predictions-head">
                        <PredictionHeader columns={visibleColumns} sort={effectiveSort} onSort={onSort} />
                    </thead>
                    <tbody id="predictions-body">
                        {loadError && (
                            <tr><td colSpan={colSpan} className="error-message">Failed to load predictions.</td></tr>
                        )}
                        {!loadError && pageRows.map((p, i) => {
                            const rowKey = `${p.player_id}|${p.week}`;
                            const isExpanded = expanded.has(rowKey);
                            return [
                                <tr
                                    key={rowKey}
                                    className={`predictions-row-expandable${isExpanded ? " expanded" : ""}`}
                                    data-player-id={p.player_id}
                                    data-week={p.week}
                                    onClick={(e) => {
                                        if (e.target.closest(".row-caret")) {
                                            e.stopPropagation();
                                            toggleExpanded(rowKey);
                                        } else {
                                            onPlayer(p.player_id, null);
                                        }
                                    }}
                                >
                                    {visibleColumns.map((c) => (
                                        <td key={c.key} className={c.cls}>
                                            {c.key === "rank"
                                                ? <><span className="row-caret">▸</span>{start + i + 1}</>
                                                : renderCell(c, p)}
                                        </td>
                                    ))}
                                </tr>,
                                isExpanded && (
                                    <BreakdownRow
                                        key={`${rowKey}-detail`}
                                        playerId={p.player_id}
                                        week={p.week}
                                        colSpan={colSpan}
                                    />
                                ),
                            ];
                        })}
                    </tbody>
                </table>
            </div>

            <Pagination page={safePage} totalPages={totalPages} onChange={onPageChange} />
        </section>
    );
}

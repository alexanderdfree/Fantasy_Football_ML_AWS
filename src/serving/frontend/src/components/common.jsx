/* Small shared building blocks. Markup + class names mirror the vanilla app
 * exactly so the (design-system-tokened) style.css styles them unchanged. */
import { fmt, sizedHeadshot, errDelta, deltaClass, fmtDelta } from "../lib/format.js";
import { TeamLogo, MatchupLabel, TeamLabel } from "./TeamLabel.jsx";

export const ERROR_METRICS = [
    { value: "rmse", label: "RMSE" },
    { value: "mae", label: "MAE" },
];
export const DEFAULT_ERROR_METRIC = ERROR_METRICS[0].value;

/* Single-select pill row (position filters, metric toggles). `options` is
 * [{value, label, disabled?, title?}]; parent owns the active value. */
export function PillGroup({ id, options, value, onChange, className = "pill-group" }) {
    return (
        <div className={className} id={id}>
            {options.map((o) => (
                <button
                    key={o.value}
                    type="button"
                    className={`pill${o.value === value ? " active" : ""}`}
                    data-value={o.value}
                    aria-pressed={o.value === value}
                    disabled={o.disabled || undefined}
                    title={o.title || undefined}
                    onClick={() => { if (!o.disabled && o.value !== value) onChange(o.value); }}
                >
                    {o.label}
                </button>
            ))}
        </div>
    );
}

export function PosBadge({ position }) {
    return <span className={`pos-badge pos-${position}`}>{position}</span>;
}

/* Icon + name cell. DST uses its bundled team logo; other players use their
 * headshot or the empty-circle placeholder when no photo is available. */
function PlayerCell({ player }) {
    const headshot = player.position === "DST"
        ? <TeamLogo abbr={player.team} className="player-headshot player-team-logo" />
        : player.headshot
            ? <img className="player-headshot" src={sizedHeadshot(player.headshot, 400)} alt="" loading="lazy" decoding="async" />
            : <div className="player-headshot" />;
    return (
        <div className="player-cell">
            {headshot}
            <span className="player-name">{player.name}</span>
        </div>
    );
}

/* Signed prediction-minus-actual delta, colored by direction (±1 reads neutral). */
function DeltaCell({ pred, actual }) {
    const d = errDelta(pred, actual);
    if (d == null) return "--";
    return <span className={deltaClass(d)}>{fmtDelta(d.toFixed(1))}</span>;
}

export function predictionCell(column, player) {
    switch (column.key) {
        case "player": return <PlayerCell player={player} />;
        case "position": return <PosBadge position={player.position} />;
        case "team": return <TeamLabel abbr={player.team} />;
        case "matchup": return <MatchupLabel opponent={player.opponent} isHome={player.is_home} />;
        case "week": return player.week;
        case "actual": return <strong>{fmt(player.actual)}</strong>;
        default: return column.delta
            ? <DeltaCell pred={player[column.delta]} actual={player.actual} />
            : fmt(player[column.key]);
    }
}

export function nextSort(sort, key) {
    return { key, order: sort.key === key && sort.order === "desc" ? "asc" : "desc" };
}

// Missing results belong at the bottom in both directions.
export function rowComparator({ key, order }, sortValue) {
    return (a, b) => {
        const va = sortValue(a, key);
        const vb = sortValue(b, key);
        if (va == null) return vb == null ? 0 : 1;
        if (vb == null) return -1;
        const cmp = typeof va === "string" || typeof vb === "string"
            ? String(va).localeCompare(String(vb))
            : va - vb;
        return order === "desc" ? -cmp : cmp;
    };
}

export function PredictionHeader({ columns, sort, onSort }) {
    return (
        <tr>
            {columns.map((column) => column.sort
                ? <SortableTh key={column.key} label={column.label} sortKey={column.sort}
                    className={column.cls} sort={sort.key} order={sort.order} onSort={onSort} />
                : <th key={column.key} className={column.cls}>{column.label}</th>
            )}
        </tr>
    );
}

/* Sortable table header cell: click cycles desc → asc; shows ▼/▲ when active. */
export function SortableTh({ label, sortKey, sort, order, onSort, className = "" }) {
    const active = sort === sortKey;
    const arrow = active ? (order === "desc" ? "▼" : "▲") : "";
    return (
        <th
            className={`${className} sortable${active ? " active-sort" : ""}`.trim()}
            data-sort={sortKey}
            onClick={() => onSort(sortKey)}
        >
            {label} <span className="sort-arrow">{arrow}</span>
        </th>
    );
}

/* Numbered pagination with «/» steppers and edge-ellipsis, mirroring the
 * vanilla renderPagination (7 visible page buttons max). */
export function Pagination({ page, totalPages, onChange }) {
    if (totalPages <= 1) return <div className="pagination" />;
    const maxVisible = 7;
    let startPage = Math.max(1, page - Math.floor(maxVisible / 2));
    const endPage = Math.min(totalPages, startPage + maxVisible - 1);
    if (endPage - startPage < maxVisible - 1) startPage = Math.max(1, endPage - maxVisible + 1);
    const pages = [];
    for (let p = startPage; p <= endPage; p++) pages.push(p);
    const ellipsis = { color: "var(--text-muted)" };
    return (
        <div className="pagination">
            <button type="button" className="page-btn" disabled={page === 1} onClick={() => onChange(page - 1)}>&laquo;</button>
            {startPage > 1 && (
                <>
                    <button type="button" className="page-btn" onClick={() => onChange(1)}>1</button>
                    <span style={ellipsis}>...</span>
                </>
            )}
            {pages.map((p) => (
                <button
                    key={p}
                    type="button"
                    className={`page-btn${p === page ? " active" : ""}`}
                    onClick={() => onChange(p)}
                >
                    {p}
                </button>
            ))}
            {endPage < totalPages && (
                <>
                    <span style={ellipsis}>...</span>
                    <button type="button" className="page-btn" onClick={() => onChange(totalPages)}>{totalPages}</button>
                </>
            )}
            <button type="button" className="page-btn" disabled={page === totalPages} onClick={() => onChange(page + 1)}>&raquo;</button>
        </div>
    );
}

export { fmt };

import { useState } from "react";
import { contract } from "../api-contract.js";
import { useChart } from "../hooks/useChart.js";
import { useJSON } from "../hooks/useJSON.js";
import { modelColors } from "../lib/chartTheme.js";
import { SOURCE_LABELS } from "../lib/predictionFilters.js";

const MODELS = contract.model_sources;
const POSITIONS = ["ALL", ...contract.positions];
const SCORING = { ppr: "Full PPR", half_ppr: "Half PPR", standard: "Standard" };
const STATUS = {
    graded: "Graded",
    scheduled: "Scheduled",
    pending_results: "Awaiting results",
    no_publication: "No pregame forecast",
    no_matches: "No matches",
    unknown_kickoff: "Kickoff unknown",
};
const timeOptions = {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: "UTC",
};
const clock = new Intl.DateTimeFormat("en-US", timeOptions);
const updateClock = new Intl.DateTimeFormat("en-US", { ...timeOptions, year: "numeric" });
const publicationClock = new Intl.DateTimeFormat("en-US", { ...timeOptions, second: "2-digit" });

function Timestamp({ value, precise = false }) {
    if (!value) return "—";
    const formatter = precise ? publicationClock : clock;
    return <time dateTime={value} title={value}>{formatter.format(new Date(value))} UTC</time>;
}

function coverage(stats) {
    return `${stats.n.toLocaleString()} / ${stats.projected.toLocaleString()}`;
}

const validDate = (v) => typeof v === "string" && Number.isFinite(Date.parse(v));
const validCounts = (s) => Number.isInteger(s?.n) && Number.isInteger(s.projected) && s.n >= 0 && s.n <= s.projected;

function validScores(scores) {
    return POSITIONS.every((pos) => {
        const stats = scores?.[pos];
        return validCounts(stats) && MODELS.every((m) => ["mae", "rmse", "bias"].every((key) => {
            const value = stats.models?.[m]?.[key];
            return stats.n ? Number.isFinite(value) : value === null;
        }));
    });
}

// An unavailable or out-of-date report schema must never look like a season of zeros.
function validReport(data, scoring) {
    return data?.schema_version === 1 && data.season === 2026 && data.scoring === scoring && validDate(data.as_of)
        && validScores(data.summary) && Array.isArray(data.weeks) && data.weeks.length > 0
        && new Set(data.weeks.map((w) => w?.week)).size === data.weeks.length
        && data.weeks.every((w) => Number.isInteger(w?.week) && w.week >= 1 && w.week <= 18
            && validScores(w.by_position) && Array.isArray(w.games) && w.games.every((g) =>
                validCounts(g) && Object.hasOwn(STATUS, g.status) && typeof g.completed === "boolean"
                && [g.game_id, g.home_team, g.away_team].every((v) => typeof v === "string" && v)
                && [g.kickoff, g.published_at, g.generated_at].every((v) => v == null || validDate(v))
                && (g.status !== "graded" || (g.completed && g.n > 0
                    && Date.parse(g.published_at) < Date.parse(g.kickoff)
                    && Date.parse(g.generated_at) < Date.parse(g.kickoff)))));
}

function Options({ id, label, choices, current, onChange }) {
    return (
        <div className="pill-group" role="group" id={id} aria-label={label}>
            {choices.map((key) => (
                <button key={key} type="button" className={`pill${key === current ? " active" : ""}`}
                    aria-pressed={key === current} onClick={() => onChange(key)}>
                    {key === "ALL" ? "All" : key.toUpperCase()}
                </button>
            ))}
        </div>
    );
}

function Trend({ weeks, position, metric, theme }) {
    const ref = useChart((palette) => ({
        type: "line",
        data: {
            labels: weeks.map((w) => w.week),
            datasets: MODELS.map((m) => ({
                label: SOURCE_LABELS[m],
                data: weeks.map((w) => w.by_position[position].models[m][metric]),
                borderColor: modelColors()[m],
                backgroundColor: modelColors()[m],
                borderWidth: 2, pointRadius: 3, spanGaps: false,
            })),
        },
        options: {
            responsive: true, maintainAspectRatio: false, animation: false,
            plugins: { legend: { display: false }, tooltip: { callbacks: { title: ([item]) => `Week ${item.label}` } } },
            interaction: { mode: "index", intersect: false },
            scales: {
                x: { title: { display: true, text: "Week" }, grid: { display: false } },
                y: { title: { display: true, text: `${metric.toUpperCase()} (points)` }, grid: { color: palette.grid } },
            },
        },
    }), [weeks, position, metric, theme]);
    return (
        <div className="season-chart">
            <canvas id="season-chart" ref={ref} role="img"
                aria-label={`Weekly ${metric.toUpperCase()} in fantasy points. Values are listed in the table below.`} />
        </div>
    );
}

function MissingPositions({ positions }) {
    if (!Array.isArray(positions)) return null;
    const missing = contract.positions.filter((pos) => !positions.includes(pos));
    return missing.length ? <small>Missing {missing.join(", ")}</small> : null;
}

function Games({ week, games }) {
    return (
        <table id={`season-games-${week}`} className="season-games">
            <caption>Week {week} · All positions · Times in UTC</caption>
            <thead>
                <tr><th>Game</th><th>Published</th><th>Kickoff</th><th>Status</th><th>Graded / projected</th><th>Forecast file</th></tr>
            </thead>
            <tbody>
                {games.map((g) => (
                    <tr key={g.game_id}>
                        <th scope="row">{g.away_team} at {g.home_team}<MissingPositions positions={g.positions} /></th>
                        <td data-label="Published"><Timestamp value={g.published_at} precise /></td>
                        <td data-label="Kickoff"><Timestamp value={g.kickoff} /></td>
                        <td className="season-status">{STATUS[g.status]}</td>
                        <td data-label="Graded / projected">{g.projected ? coverage(g) : "—"}</td>
                        <td data-label="Forecast file">{g.sha256 ? <code title={`SHA-256 ${g.sha256}`}>{String(g.sha256).slice(0, 10)}</code> : "—"}</td>
                    </tr>
                ))}
            </tbody>
        </table>
    );
}

function Week({ row, metric, position }) {
    const [open, setOpen] = useState(false);
    const { week, games, by_position } = row;
    const stats = by_position[position];
    const graded = games.filter((g) => g.status === "graded").length;
    const status = games.length && games.every((g) => g.status === games[0].status) ? games[0].status : null;
    return (
        <>
            <tr id={`season-week-${week}`} className="season-week-row">
                <th scope="row">
                    <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
                        <span aria-hidden="true">{open ? "▾" : "▸"}</span> Week {week}
                    </button>
                </th>
                <td data-label="Games graded">{status && status !== "graded" ? STATUS[status] : `${graded} / ${games.length}`}</td>
                <td data-label="Graded / projected">{stats.projected ? coverage(stats) : "—"}</td>
                {MODELS.map((m) => <td key={m} data-label={SOURCE_LABELS[m]}>{stats.models[m][metric]?.toFixed(2) ?? "—"}</td>)}
            </tr>
            {open && <tr className="season-game-row"><td colSpan={7}><Games week={week} games={games} /></td></tr>}
        </>
    );
}

export function SeasonAccuracyView({ scoring, theme }) {
    const [position, setPosition] = useState("ALL");
    const [metric, setMetric] = useState("mae");
    const { data, error } = useJSON(`/api/season_accuracy?scoring=${scoring}`);
    if (error || (data !== undefined && !validReport(data, scoring))) {
        return <p role="alert" className="error-message">2026 season accuracy is unavailable. Reload to try again.</p>;
    }
    if (!data) return <p role="status" className="arch-loading">Loading the 2026 season…</p>;

    const summary = data.summary[position];
    const games = data.weeks.flatMap((w) => w.games);
    const graded = games.filter((g) => g.status === "graded").length;
    const completed = games.filter((g) => g.completed).length;
    const partial = data.weeks.filter((w) => w.games.some(g => g.status === "graded")
        && w.games.some(g => g.status !== "graded"));
    // Once the final scheduled correction pass runs, this is a historical report.
    const age = Date.now() - Date.parse(data.as_of);
    const overdue = age > 36 * 3600_000 && Date.parse(data.as_of) < Date.UTC(2027, 0, 31)
        && !document.documentElement.hasAttribute("data-offline-preview");
    const explanation = metric === "mae" ? "MAE measures the average size of a miss." : "RMSE gives larger misses more weight.";
    return (
        <section id="view-season-accuracy" className="view active">
            {data.refresh_failed && (
                <p className="degraded-banner" role="status">Could not refresh the tracker. Showing the last available report.</p>
            )}
            {!data.refresh_failed && overdue && (
                <p className="degraded-banner" role="status">This report is over 36 hours old. Recent games or corrections may be missing.</p>
            )}
            <div className="season-controls">
                <Options id="season-position-filter" label="Position" choices={POSITIONS} current={position} onChange={setPosition} />
                <Options id="season-metric-filter" label="Error metric" choices={["mae", "rmse"]} current={metric} onChange={setMetric} />
            </div>
            <section id="season-summary" aria-labelledby="season-summary-heading">
                <div className="season-heading">
                    <h3 id="season-summary-heading">Season {metric.toUpperCase()} · {SCORING[scoring]}</h3>
                    <span>Updated <time dateTime={data.as_of}>{updateClock.format(new Date(data.as_of))} UTC</time></span>
                </div>
                <p>{explanation} Lower is better. Positive bias means forecasts ran high.</p>
                {summary.n > 0 ? (
                    <>
                        <dl className="season-models">
                            {MODELS.map((model) => {
                                const values = summary.models[model];
                                return (
                                    <div key={model} data-model={model} style={{ "--series": modelColors()[model] }}>
                                        <dt>{SOURCE_LABELS[model]}</dt>
                                        <dd className="season-value">{values[metric].toFixed(2)}</dd>
                                        <dd>Bias {values.bias > 0 ? "+" : ""}{values.bias.toFixed(2)}</dd>
                                    </div>
                                );
                            })}
                        </dl>
                        <Trend weeks={data.weeks} position={position} metric={metric} theme={theme} />
                    </>
                ) : <p role="status" className="season-empty">No graded player-weeks for this selection.</p>}
                <div className="season-coverage" aria-live="polite">
                    <span><strong>{coverage(summary)}</strong> player-weeks graded</span>
                    <span><strong>{graded} / {completed}</strong> completed games graded across all positions</span>
                </div>
                {partial.map(w => (
                    <p className="season-partial" key={w.week}>Week {w.week} is partial · {w.games.filter(g => g.status === "graded").length} of {w.games.length} games graded</p>
                ))}
            </section>
            <div className="season-heading">
                <h3>Weekly {metric.toUpperCase()}</h3>
                <span>Select a week for publication times and coverage by game.</span>
            </div>
            <div className="table-container">
                <table id="season-weeks" aria-label={`Weekly ${metric.toUpperCase()} in fantasy points`}>
                    <thead>
                        <tr>
                            <th>Week</th><th>Games graded</th><th>Graded / projected</th>
                            {MODELS.map((m) => <th key={m}>{SOURCE_LABELS[m]}</th>)}
                        </tr>
                    </thead>
                    <tbody>
                        {data.weeks.map((row) => <Week key={row.week} row={row} position={position} metric={metric} />)}
                    </tbody>
                </table>
            </div>
            <details className="season-method">
                <summary>How are forecasts graded?</summary>
                <p>Each game uses the last forecast published to the production feed before its scheduled kickoff. A browser may have fetched that update later. The forecast file ID is the start of its SHA-256 digest. Model versions can change over the season.</p>
                <p>All four models use the same player-weeks with observed results and complete projections. Every graded player-week counts equally in the season totals.</p>
                <p>Actual points use only the stats each position forecasts. For example, a receiver’s rushing yards are excluded. Defense scores include scoreboard points allowed. Your scoring format determines the value of receptions.</p>
                <p>Projected counts include published rows for completed games. Missing rows, including kicker and defense forecasts absent early in Week 1, are excluded. Missing results stay ungraded. Dashes indicate unavailable data. Expert comparisons use different scoring components and appear separately.</p>
            </details>
        </section>
    );
}

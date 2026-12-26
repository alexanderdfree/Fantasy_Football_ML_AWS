import { useState } from "react";
import { DEFAULT_ERROR_METRIC, ERROR_METRICS } from "../components/common.jsx";
import { contract } from "../api-contract.js";
import { useChart } from "../hooks/useChart.js";
import { useJSON } from "../hooks/useJSON.js";
import { modelColors } from "../lib/chartTheme.js";
import { SOURCE_LABELS } from "../lib/predictionFilters.js";

const MODELS = contract.model_sources;
const POSITIONS = ["ALL", ...contract.positions];
const OFFENSE = ["ALL", "QB", "RB", "WR", "TE"];
const SOURCES = { models: "Models", espn: "ESPN", sleeper: "Sleeper (RotoWire)", nflcom: "NFL.com" };
const LABELS = { ...SOURCE_LABELS, ...SOURCES, ALL: "All" };
const METRICS = ERROR_METRICS.map(({ value }) => value);

function seriesColor(key) {
    if (key === "espn") return "#f97316";
    return modelColors()[key === "sleeper" ? "rotowire" : key];
}

const SCORING = { ppr: "Full PPR", half_ppr: "Half PPR", standard: "Standard" };
const STATUS = {
    graded: "Graded",
    scheduled: "Scheduled",
    pending_results: "Awaiting results",
    no_publication: "No pregame forecast",
    no_matches: "No matches",
    no_projection: "No eligible projection",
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

function validMetrics(values, n) {
    return [...METRICS, "bias"].every(key => n ? Number.isFinite(values?.[key]) : values?.[key] === null);
}

function validScores(scores) {
    return POSITIONS.every((pos) => {
        const stats = scores?.[pos];
        return validCounts(stats) && MODELS.every((m) => validMetrics(stats.models?.[m], stats.n));
    });
}

function pregame(game) {
    return game.completed && Date.parse(game.published_at) < Date.parse(game.kickoff)
        && Date.parse(game.generated_at) < Date.parse(game.kickoff);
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
                && (g.status !== "graded" || (g.n > 0 && pregame(g)))));
}

// Keep the selected provider's denominator, scores and game status together.
// A game can have graded model forecasts and no eligible expert projection.
function expertGame(game, source) {
    const counts = game.experts?.[source];
    if (!validCounts(counts) || counts.projected > game.projected || (counts.projected && !pregame(game))) return null;
    let status = game.status;
    if (counts.n) status = "graded";
    else if (counts.projected) status = game.status === "pending_results" ? "pending_results" : "no_matches";
    else if (game.published_at) status = "no_projection";
    return { ...game, n: counts.n, projected: counts.projected, status, positions: undefined };
}

function selectedReport(data, source, position) {
    if (source === "nflcom") return null;
    const scores = (byPosition) => {
        const row = byPosition[position];
        if (source === "models") return { n: row.n, projected: row.projected, series: row.models };
        const stats = row.experts?.[source];
        if (!validCounts(stats) || stats.projected > row.projected || !validMetrics(stats, stats.n)) return null;
        return { n: stats.n, projected: stats.projected, series: { [source]: stats } };
    };
    const summary = scores(data.summary);
    if (!summary) return null;
    const weeks = data.weeks.map(w => ({
        week: w.week, stats: scores(w.by_position),
        games: source === "models" ? w.games : w.games.map(g => expertGame(g, source)),
    }));
    if (weeks.some(w => !w.stats || w.games.includes(null))) return null;
    return { weeks, summary, series: source === "models" ? MODELS : [source] };
}

function Options({ id, label, choices, current, onChange }) {
    return (
        <div className="pill-group" role="group" id={id} aria-label={label}>
            {choices.map((key) => (
                <button key={key} type="button" className={`pill${key === current ? " active" : ""}`}
                    aria-pressed={key === current} onClick={() => onChange(key)}>
                    {LABELS[key] ?? key.toUpperCase()}
                </button>
            ))}
        </div>
    );
}

function Trend({ weeks, series, metric, theme }) {
    const ref = useChart((palette) => ({
        type: "line",
        data: {
            labels: weeks.map((w) => w.week),
            datasets: series.map((m) => ({
                label: LABELS[m],
                data: weeks.map((w) => w.stats.series[m][metric]),
                borderColor: seriesColor(m),
                backgroundColor: seriesColor(m),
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
    }), [weeks, series, metric, theme]);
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

function Games({ week, games, source }) {
    return (
        <table id={`season-games-${week}`} className="season-games">
            <caption>Week {week} · {SOURCES[source]} · {source === "models" ? "All positions" : "All offensive positions"} · Times in UTC</caption>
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

function Week({ row, metric, source, series }) {
    const [open, setOpen] = useState(false);
    const { week, games, stats } = row;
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
                {series.map((m) => <td key={m} data-label={LABELS[m]}>{stats.series[m][metric]?.toFixed(2) ?? "—"}</td>)}
            </tr>
            {open && <tr className="season-game-row"><td colSpan={3 + series.length}><Games week={week} games={games} source={source} /></td></tr>}
        </>
    );
}

export function SeasonAccuracyView({ scoring, theme }) {
    const [source, setSource] = useState("models");
    const [position, setPosition] = useState("ALL");
    const [metric, setMetric] = useState(DEFAULT_ERROR_METRIC);
    const { data, error } = useJSON(`/api/season_accuracy?scoring=${scoring}`);
    if (error || (data !== undefined && !validReport(data, scoring))) {
        return <p role="alert" className="error-message">2026 season accuracy is unavailable. Reload to try again.</p>;
    }
    if (!data) return <p role="status" className="arch-loading">Loading the 2026 season…</p>;

    const report = selectedReport(data, source, position);
    const changeSource = (next) => {
        if (next !== "models" && !OFFENSE.includes(position)) setPosition("ALL");
        setSource(next);
    };
    // Once the final scheduled correction pass runs, this is a historical report.
    const age = Date.now() - Date.parse(data.as_of);
    const overdue = age > 36 * 3600_000 && Date.parse(data.as_of) < Date.UTC(2027, 0, 31)
        && !document.documentElement.hasAttribute("data-offline-preview");
    return (
        <section id="view-season-accuracy" className="view active">
            {data.refresh_failed && (
                <p className="degraded-banner" role="status">Could not refresh the tracker. Showing the last available report.</p>
            )}
            {!data.refresh_failed && overdue && (
                <p className="degraded-banner" role="status">This report is over 36 hours old. Recent games or corrections may be missing.</p>
            )}
            <div className="season-controls">
                <Options id="season-source-filter" label="Forecast source" choices={Object.keys(SOURCES)} current={source} onChange={changeSource} />
                {report && <>
                    <Options id="season-position-filter" label="Position" choices={source === "models" ? POSITIONS : OFFENSE} current={position} onChange={setPosition} />
                    <Options id="season-metric-filter" label="Error metric" choices={METRICS} current={metric} onChange={setMetric} />
                </>}
            </div>
            {report ? (
                <SeasonReport report={report} source={source} metric={metric} scoring={scoring} asOf={data.as_of} theme={theme} />
            ) : (
                <section className="season-unavailable" role="status">
                    <h3>{SOURCES[source]} accuracy is unavailable</h3>
                    {source === "nflcom" ? (
                        <p><a href="https://espnpressroom.com/feature/nfl-fantasy-is-moving-to-espn-fantasy-your-questions-answered/">NFL Fantasy moved to ESPN in 2026</a>.
                            Our pregame files have no separate NFL.com forecasts. Select ESPN to see those projections graded once.</p>
                    ) : <p>This report has no verified {SOURCES[source]} results. Check again after the next refresh.</p>}
                </section>
            )}
        </section>
    );
}

function SeasonReport({ report, source, metric, scoring, asOf, theme }) {
    const { weeks, summary, series } = report;
    const games = weeks.flatMap(w => w.games);
    const graded = games.filter(g => g.status === "graded").length;
    const completed = games.filter(g => g.completed).length;
    const partial = weeks.filter(w => w.games.some(g => g.status === "graded") && w.games.some(g => g.status !== "graded"));
    const explanation = metric === "rmse" ? "RMSE gives larger misses more weight." : "MAE measures the average size of a miss.";
    return (
        <>
            <section id="season-summary" aria-labelledby="season-summary-heading">
                <div className="season-heading">
                    <h3 id="season-summary-heading">Season {metric.toUpperCase()} · {SCORING[scoring]}</h3>
                    <span>Updated <time dateTime={asOf}>{updateClock.format(new Date(asOf))} UTC</time></span>
                </div>
                {source !== "models" && (
                    <p className="season-source-note">
                        {source === "espn"
                            ? "ESPN projections are graded against ESPN’s official fantasy points."
                            : "Sleeper projections from RotoWire are graded on nine matching offensive stats."}
                        {" "}Player coverage and scoring rules vary by source. Track each source separately over time.
                    </p>
                )}
                <p>{explanation} Lower is better. Positive bias means forecasts ran high.</p>
                {summary.n > 0 ? (
                    <>
                        <dl className="season-models">
                            {series.map((model) => {
                                const values = summary.series[model];
                                return (
                                    <div key={model} data-model={model} style={{ "--series": seriesColor(model) }}>
                                        <dt>{LABELS[model]}</dt>
                                        <dd className="season-value">{values[metric].toFixed(2)}</dd>
                                        <dd>Bias {values.bias > 0 ? "+" : ""}{values.bias.toFixed(2)}</dd>
                                    </div>
                                );
                            })}
                        </dl>
                        <Trend weeks={weeks} series={series} metric={metric} theme={theme} />
                    </>
                ) : <p role="status" className="season-empty">No graded player-weeks for this selection.</p>}
                <div className="season-coverage" aria-live="polite">
                    <span><strong>{summary.projected ? coverage(summary) : "—"}</strong> player-weeks graded</span>
                    <span><strong>{graded} / {completed}</strong> completed games graded across {source === "models" ? "all positions" : "all offensive positions"}</span>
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
                <table id="season-weeks" data-source={source} aria-label={`Weekly ${metric.toUpperCase()} in fantasy points`}>
                    <thead>
                        <tr>
                            <th>Week</th><th>Games graded</th><th>Graded / projected</th>
                            {series.map((m) => <th key={m}>{LABELS[m]}</th>)}
                        </tr>
                    </thead>
                    <tbody>
                        {weeks.map((row) => <Week key={row.week} row={row} source={source} series={series} metric={metric} />)}
                    </tbody>
                </table>
            </div>
            <details className="season-method">
                <summary>How are forecasts graded?</summary>
                <p>Each game uses the last forecast file published to the production feed before its scheduled kickoff. The file ID is the start of its SHA-256 digest. Each graded player-week counts equally in the season totals.</p>
                {source === "models" ? (
                    <>
                        <p>All four models use the same player-weeks with observed results and complete projections. Model versions can change over the season.</p>
                        <p>Actual points use only the stats each position forecasts. For example, a receiver’s rushing yards are excluded. Defense scores include scoreboard points allowed. Your scoring format determines the value of receptions.</p>
                        <p>Missing rows, including kicker and defense forecasts absent early in Week 1, are excluded.</p>
                    </>
                ) : (
                    <>
                        <p>ESPN and Sleeper cover quarterbacks, running backs, wide receivers and tight ends. The player-week count follows the position filter. Game counts cover all four positions.</p>
                        <p>We count forecasts with a value in all three scoring formats and exclude all-zero placeholders. A forecast needs a matching result in all three formats to receive a grade.</p>
                        {source === "espn" ? (
                            <p>ESPN can report results before the weekly NFL box scores arrive. We require a recorded event or separate evidence of participation. We subtract half a point per reception from ESPN’s Full PPR total for Half PPR and a full point for Standard.</p>
                        ) : (
                            <p>Sleeper totals include passing, rushing and receiving yards and touchdowns, interceptions, receptions and fumbles lost. We exclude two early Week 1 publications because we could not verify that they used the same nine stats.</p>
                        )}
                    </>
                )}
                <p>Projected counts include eligible forecasts for completed games. Missing results stay ungraded. Dashes indicate unavailable data.</p>
            </details>
        </>
    );
}

/* Matched weekly evaluation, fixed per-model records, and historical releases. */
import { useMemo, useState } from "react";
import { useJSON } from "../hooks/useJSON.js";
import { contract } from "../api-contract.js";
import { SOURCE_LABELS } from "../lib/predictionFilters.js";
import { fmt } from "../lib/format.js";
import { modelColors } from "../lib/chartTheme.js";
import { useChart } from "../hooks/useChart.js";
import { DEFAULT_ERROR_METRIC, ERROR_METRICS, PillGroup, SortableTh, nextSort, rowComparator } from "../components/common.jsx";

const MODELS = contract.model_sources;
const FAMILY_LABELS = { ALL: "All", ...SOURCE_LABELS };

function familyColor(family) {
    const COLORS = modelColors();
    return COLORS[family] || COLORS.actual;
}

const GROUPS = [{ id: "offense", label: "Offense" }, { id: "k", label: "Kickers" }, { id: "dst", label: "D/ST" }];
const REASONS = {
    no_regular_season_rows: "No regular-season rows are available for this selection.",
    shared_actual_components_missing: "The observed stats needed for this comparison are unavailable.",
    required_forecasts_missing: "A required source has no matching forecasts.",
    no_common_source_rows: "The sources have no player-weeks in common.",
};

function TimelineChart({ weekly, sources, labels, theme, metric, edges = false }) {
    const label = metric.toUpperCase();
    const ref = useChart((t) => {
        const COLORS = modelColors();
        return {
            type: "line",
            data: {
                labels: weekly.map((w) => `Wk ${w.week}`),
                datasets: (edges ? MODELS : sources).map((m) => ({
                    label: labels[m],
                    data: weekly.map((w) => (edges ? w.edges : w[metric])?.[m] ?? null),
                    borderColor: COLORS[m] || "#f97316",
                    backgroundColor: COLORS[m] || "#f97316",
                    borderDash: MODELS.includes(m) ? [] : [6, 4],
                    tension: 0,
                    pointRadius: 2,
                    borderWidth: 2,
                    spanGaps: false,
                })),
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } },
                    title: { display: true, text: edges ? `Each model’s ${label} edge vs experts` : `Weekly ${label} — same player-weeks`, color: t.heading, font: { size: 12, weight: "600" }, padding: { bottom: 8 } },
                },
                scales: {
                    y: { title: { display: true, text: edges ? `Expert ${label} − model ${label} (positive is better)` : `${label} (shared-component points)` }, grid: { color: t.grid } },
                    x: { grid: { display: false } },
                },
            },
        };
    }, [weekly, sources, labels, theme, metric, edges]);
    return <canvas ref={ref} />;
}

const EDGE_VERDICTS = { model: "interval above zero", experts: "interval below zero", tie: "interval includes zero" };

function signed(value) {
    return `${value > 0 ? "+" : ""}${value.toFixed(2)}`;
}

/* Season edge with its paired, player-clustered 95% interval; a tie when it spans zero. */
function SeasonEdge({ report, metric }) {
    if (report?.edge == null || !report.edge_ci) return null;
    const [low, high] = report.edge_ci;
    return (
        <span className={"comparison-gap" + (report.edge_verdict === "tie" ? "" : " comparison-gap-decided")}>
            Season {metric.toUpperCase()} edge {signed(report.edge)} [{signed(low)}, {signed(high)}] · {EDGE_VERDICTS[report.edge_verdict] || report.edge_verdict}
        </span>
    );
}

function EdgeValue({ value }) {
    if (value == null) return <span className="delta-neutral">--</span>;
    const cls = value >= 0.02 ? "delta-positive" : value <= -0.02 ? "delta-negative" : "delta-neutral";
    const sign = value > 0 ? "+" : "";
    return <span className={cls}>{`${sign}${value.toFixed(2)}`}</span>;
}

// Every filter participates in the cache key; responses never relabel old data.
const timelineCache = new Map();

function useTimeline(scoring, { group = "offense", season = "", metric = DEFAULT_ERROR_METRIC, releasesOnly = false } = {}) {
    const requested = `/api/timeline?${new URLSearchParams({ scoring, group, metric, ...(season ? { season } : {}) })}`;
    // The same changelog travels with every response. For release notes only,
    // reuse any loaded or pending timeline before asking for a new evaluation.
    const query = releasesOnly
        ? [...timelineCache].find(([, result]) => result.data)?.[0] ?? timelineCache.keys().next().value ?? requested
        : requested;
    const { data, error } = useJSON(query, timelineCache);
    if (!releasesOnly && data?.metric && data.metric !== metric) {
        return { error: "The report used a different metric. Reload to try again." };
    }
    return { payload: data, error: error?.message };
}

export function TimelineView({ scoring, theme }) {
    const [group, setGroup] = useState("offense");
    const [season, setSeason] = useState("");
    const [requestedMetric, setMetric] = useState(DEFAULT_ERROR_METRIC);
    const { payload, error } = useTimeline(scoring, { group, season, metric: requestedMetric });
    // Older schema-v2 responses have no metric key. Their edges and records
    // are MAE-only, even if the request asked for RMSE.
    const legacy = payload && !payload.metric;
    const metric = legacy ? "mae" : requestedMetric;
    const label = metric.toUpperCase();
    const [sort, setSort] = useState({ key: "week", order: "desc" });

    const labels = (payload && payload.model_labels) || FAMILY_LABELS;
    const weekly = (payload && payload.weekly) || [];
    const summary = (payload && payload.summary) || null;
    const sources = payload?.sources || [];
    const expertLabels = (payload?.experts || []).map((key) => labels[key] || key);
    const expertNames = expertLabels.length > 1
        ? `${expertLabels.slice(0, -1).join(", ")} and ${expertLabels[expertLabels.length - 1]}`
        : expertLabels.join("");

    const onSort = (key) => setSort((s) => nextSort(s, key));
    const sortedWeekly = useMemo(() => [...weekly].sort(
        rowComparator(sort, (row, key) => row[metric]?.[key] ?? row[key]),
    ), [weekly, sort, metric]);

    return (
        <section id="view-timeline" className="view active">
            <div className="accuracy-controls">
                <div className="pill-group" role="group" aria-label="Weekly accuracy comparison group">
                    {(payload?.groups || GROUPS).map((option) => (
                        <button key={option.id} type="button" aria-pressed={group === option.id}
                            className={`pill${group === option.id ? " active" : ""}`}
                            onClick={() => setGroup(option.id)}>{option.label}</button>
                    ))}
                </div>
                {legacy
                    ? <span className="results-info">This report only includes MAE.</span>
                    : <PillGroup id="timeline-metric-toggle" options={ERROR_METRICS} value={metric} onChange={setMetric} />}
                <label>Season {" "}
                    <select aria-label="Weekly accuracy season" value={season} onChange={(e) => setSeason(e.target.value)}>
                        <option value="">Latest</option>
                        {(payload?.seasons || (season ? [Number(season)] : [])).map((year) => <option key={year} value={year}>{year}</option>)}
                    </select>
                </label>
            </div>
            {error && <p className="error-message">Could not load weekly accuracy. {error}</p>}
            {!error && !payload && <p className="arch-loading">Loading weekly accuracy…</p>}

            {payload && summary && (
                <>
                    <div className="section-header">Each Model’s Season Record</div>
                    <p className="results-info">
                        {payload.season ? `${payload.season} · ` : ""}{payload.positions.join(" / ")} · {expertNames} · {summary.n} common player-weeks
                    </p>
                    {payload.evaluation_season_note && <p className="results-info">{payload.evaluation_season_note}</p>}
                    {payload.information_set_note && <p className="results-info">{payload.information_set_note}</p>}
                    {summary.reason && <p className="error-message">{REASONS[summary.reason]}</p>}
                    <div className="timeline-track-card">
                        <div className="stat-block-row">
                            {MODELS.map((model) => (
                                <div className="stat-block" key={model}>
                                    <span className="stat-block-label">{labels[model]} · {label}</span>
                                    <span className="stat-block-value neutral">{fmt(summary.models[model][metric], 2)}</span>
                                    <span>Beat {payload.experts.length > 1 ? "every expert" : expertNames}: {summary.models[model].beat_experts} / {summary.models[model].evaluated_weeks} weeks</span>
                                    <SeasonEdge metric={metric} report={summary.models[model]} />
                                </div>
                            ))}
                        </div>
                    </div>
                    <p className="results-info">
                        Season {label} uses all matched player-weeks together. {summary.evaluated_weeks} / {summary.total_weeks} weeks evaluable.
                        A positive edge means the model had lower {label} than every required expert on the common sample.
                        The 95% interval resamples whole players and selects the best expert in each draw.
                        These records describe each model on {label} alone. Models vs experts requires both RMSE and MAE to name a winner.
                    </p>
                    <details className="results-info">
                        <summary>Scoring and coverage</summary>
                        <p>Common rows / eligible rows: {summary.n} / {summary.cohort_n}. Matching observed stats: {summary.actual_n}.</p>
                        <p>Forecast coverage with matching actuals: {sources.map((source) => `${labels[source] || source} ${summary.source_n[source]}`).join(" · ")}. As on Models vs experts, all sources are graded on the same player-weeks and projected stats.</p>
                        {Object.entries(payload.scoring_components).map(([position, components]) => (
                            <p key={position}>{position}: {components.map((name) => name.replace(/_/g, " ")).join(", ")}.</p>
                        ))}
                        {Object.entries(payload.excluded_sources).map(([source, reason]) => <p key={source}>{reason}</p>)}
                        <p>Missing stats or forecasts reduce every source’s sample equally. An unavailable required source leaves a gap in the charts.</p>
                    </details>

                    <div className="section-header">Season Accuracy Trend</div>
                    <div className="charts-row">
                        <div className="chart-box"><TimelineChart metric={metric} weekly={weekly} sources={sources} labels={labels} theme={theme} /></div>
                        <div className="chart-box"><TimelineChart metric={metric} weekly={weekly} sources={sources} labels={labels} theme={theme} edges /></div>
                    </div>

                    <div className="section-header">Forecast errors by week</div>
                    <div className="results-info">
                        Common rows / eligible rows · lower {label} is better · expand a week’s coverage for missing data
                    </div>
                    <div className="table-container">
                        <table id="timeline-table">
                            <thead>
                                <tr>
                                    <SortableTh label="Wk" sortKey="week" className="col-week" sort={sort.key} order={sort.order} onSort={onSort} />
                                    <SortableTh label="Common rows" sortKey="n" sort={sort.key} order={sort.order} onSort={onSort} />
                                    {sources.map((source) => <SortableTh key={source} label={labels[source]} sortKey={source} className="col-pred" sort={sort.key} order={sort.order} onSort={onSort} />)}
                                </tr>
                            </thead>
                            <tbody>
                                {sortedWeekly.map((w) => (
                                    <tr key={w.week}>
                                        <td className="col-week"><strong>{w.week}</strong></td>
                                        <td>
                                            <details>
                                                <summary>{w.n} / {w.cohort_n}</summary>
                                                {w.reason && <p>{REASONS[w.reason]}</p>}
                                                <p>Matching observed stats: {w.actual_n}</p>
                                                {sources.map((source) => <p key={source}>{labels[source]}: {w.source_n[source]}</p>)}
                                            </details>
                                        </td>
                                        {sources.map((source) => (
                                            <td key={source} className="col-pred" title={MODELS.includes(source) && w.edges?.[source] != null ? `${label} edge vs experts ${w.edges[source].toFixed(3)}` : undefined}>{fmt(w[metric]?.[source], 2)}</td>
                                        ))}
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </>
            )}
        </section>
    );
}

function ReleaseError({ release, metric, label }) {
    const value = release[metric];
    if (!Number.isFinite(value)) return null;
    const previous = release[`prev_${metric}`];
    const gain = Number.isFinite(previous) ? +(previous - value).toFixed(2) : null;
    return (
        <>
            <div className="release-metric">
                <span className="release-metric-label">{label}</span>
                <span className="release-metric-value">{fmt(value, 2)}</span>
            </div>
            <div className="release-metric">
                <span className="release-metric-label">{label} gain</span>
                <span className="release-metric-value">
                    {gain == null ? <span className="delta-neutral">baseline</span> : <EdgeValue value={gain} />}
                </span>
            </div>
        </>
    );
}

export function ReleaseNotesView({ scoring = "ppr" }) {
    const { payload, error } = useTimeline(scoring, { releasesOnly: true });
    const [family, setFamily] = useState("ALL");
    const releases = payload?.releases || [];
    const families = ["ALL", ...new Set(releases.map((r) => r.family))];
    const shownReleases = family === "ALL" ? releases : releases.filter((r) => r.family === family);

    return (
        <section id="view-releases" className="view active">
            {error && <p className="error-message">Could not load release notes. {error}</p>}
            {!error && !payload && <p className="arch-loading">Loading release notes…</p>}
            {payload && !releases.length && <p className="results-info">No model releases have been published yet.</p>}
            {releases.length > 0 && (
                <>
                    <div className="release-controls">
                        <div className="pill-group" role="group" aria-label="Model family">
                            {families.map((f) => (
                                <button
                                    key={f}
                                    type="button"
                                    aria-pressed={family === f}
                                    className={`pill${family === f ? " active" : ""}`}
                                    onClick={() => setFamily(f)}
                                >
                                    {FAMILY_LABELS[f] || payload.model_labels?.[f] || f}
                                </button>
                            ))}
                        </div>
                    </div>
                    <div className="release-list">
                        {shownReleases.map((r) => {
                            return (
                                <div className="release-item" key={r.version}>
                                    <div className="release-rail">
                                        <span className="release-dot" style={{ background: familyColor(r.family) }} />
                                        <span className="release-line" />
                                    </div>
                                    <div className="release-card">
                                        <div className="release-head">
                                            <span className="meta-badge">{r.version}</span>
                                            <span className="release-title">{r.title}</span>
                                            <span className="release-model">{r.model}</span>
                                            <span className="release-date">{r.date}</span>
                                        </div>
                                        <p className="release-summary">{r.summary}</p>
                                        <div className="release-metrics">
                                            {ERROR_METRICS.map(({ value, label }) => (
                                                <ReleaseError key={value} release={r} metric={value} label={label} />
                                            ))}
                                            <div className="release-metric">
                                                <span className="release-metric-label">R²</span>
                                                <span className="release-metric-value">{r.r2 != null ? Number(r.r2).toFixed(3) : "--"}</span>
                                            </div>
                                        </div>
                                    </div>
                                </div>
                            );
                        })}
                    </div>
                </>
            )}
        </section>
    );
}

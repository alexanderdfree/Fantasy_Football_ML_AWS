import { useMemo, useState } from "react";
import { contract } from "../api-contract.js";
import { formatTargetMae } from "../lib/format.js";
import { MODEL_COLUMNS, SOURCE_LABELS } from "../lib/predictionFilters.js";
import { modelColors } from "../lib/chartTheme.js";
import { useChart } from "../hooks/useChart.js";
import { useJSON } from "../hooks/useJSON.js";
import { PillGroup, PosBadge } from "../components/common.jsx";

const POSITION_OPTIONS = contract.positions.map(v => ({ value: v, label: v }));
// /api/metrics indexes results by display name; other endpoints use model IDs.
const METRIC_NAMES = { ridge: "Ridge Regression", nn: "Neural Network", attn_nn: "Attention NN", lgbm: "LightGBM" };

function MetricCard({ title, prefix, overall }) {
    return (
        <div className="metric-card">
            <div className="metric-card-header">{title}</div>
            <div className="metric-card-body" id={`${prefix}-metrics`}>
                {["mae", "rmse", "r2"].map(key => (
                    <div key={key} className="metric-row">
                        <span className="metric-label">{key === "r2" ? "R²" : key.toUpperCase()}</span>
                        <span className="metric-value" id={`${prefix}-${key}`}>{overall?.[key]?.toFixed(3) ?? "--"}</span>
                    </div>
                ))}
            </div>
        </div>
    );
}

/* Per-position model detail card (target MAE table, feature badges, NN arch). */
function PositionModelDetail({ pos, detail, scoring }) {
    if (!detail) {
        return <p className="pos-model-empty">Loading...</p>;
    }
    const d = detail;
    const tm = d.target_metrics || {};

    // Total row is always in fantasy points (aggregator output), so no unit formatting.
    const totalM = tm["total"] || {};
    const totalCell = (v) => (v != null ? <strong>{v.toFixed(2)}</strong> : <strong>--</strong>);

    const arch = d.architecture || {};
    const backbone = (arch.backbone || []).join(" > ");

    return (
        <div className="pos-model-card">
            <div className="pos-model-header">
                <PosBadge position={pos} />
                <span className="pos-model-name">{d.label} Model</span>
                <span className="pos-model-meta">{d.n_features || "?"} features &middot; {d.n_samples_test || "?"} test samples</span>
            </div>

            <div className="pos-model-section-label">Raw-Stat Targets</div>
            <div className="table-container pos-model-table-wrap">
                <table className="pos-model-table">
                    <thead>
                        <tr>
                            <th>Target</th>
                            <th>Formula</th>
                            {MODEL_COLUMNS.map(({ key, label }) => <th key={key}>{label} MAE</th>)}
                        </tr>
                    </thead>
                    <tbody>
                        {(d.targets || []).map((t) => {
                            // Per-target rows render MAE in the target's native unit
                            // (yards / TDs / receptions), plus a fantasy-point
                            // equivalent for count-style targets (formatTargetMae).
                            const m = tm[t.key] || {};
                            return (
                                <tr key={t.key}>
                                    <td className="tm-name">{t.label}</td>
                                    <td className="tm-formula">{t.formula}</td>
                                    {MODEL_COLUMNS.map(({ key }) => (
                                        <td className="tm-val" key={key}>{formatTargetMae(m[`${key}_mae`], t.key, m.unit, scoring)}</td>
                                    ))}
                                </tr>
                            );
                        })}
                        <tr className="tm-total-row">
                            <td className="tm-name"><strong>Total (fantasy points)</strong></td>
                            <td className="tm-formula">{d.adjustments || ""}</td>
                            {MODEL_COLUMNS.map(({ key }) => <td className="tm-val" key={key}>{totalCell(totalM[`${key}_mae`])}</td>)}
                        </tr>
                    </tbody>
                </table>
            </div>

            <div className="pos-model-section-label">Position-Specific Features</div>
            <div className="feature-badges">
                {(d.specific_features || []).map((f) => <span key={f} className="feature-badge">{f}</span>)}
            </div>

            <div className="pos-model-section-label">Neural Network Architecture</div>
            <div className="arch-info">Shared backbone <span className="arch-val">[{backbone}]</span> &rarr; {(d.targets || []).length} heads (hidden: <span className="arch-val">{arch.head_hidden || "?"}</span>)</div>
        </div>
    );
}

/* Collect every position that appears in any model's by_position — union so
 * charts render the full set even if one model is missing a row. */
function buildPositionChartData(metrics) {
    const colors = modelColors();
    const series = contract.model_sources.map(key => {
        const rows = metrics[METRIC_NAMES[key]]?.by_position ?? [];
        return { key, byPos: new Map(rows.map(row => [row.position, row])) };
    }).filter(({ byPos }) => byPos.size);
    const positions = contract.positions.filter(pos => series.some(({ byPos }) => byPos.has(pos)));
    const buildDatasets = metric => series.map(({ key, byPos }) => ({
        label: SOURCE_LABELS[key],
        data: positions.map(pos => byPos.get(pos)?.[metric] ?? null),
        backgroundColor: colors[`${key}Bg`],
        borderColor: colors[key],
        borderWidth: 1.5,
    }));

    return { positions, maeDatasets: buildDatasets("mae"), r2Datasets: buildDatasets("r2") };
}

function PositionBarChart({ id, labels, datasets, title, theme }) {
    const canvasRef = useChart((palette) => {
        if (!labels || !datasets) return null;
        return {
            type: "bar",
            data: { labels, datasets },
            options: {
                responsive: true,
                plugins: { title: { display: true, text: title, color: palette.heading } },
                scales: { y: { beginAtZero: true, grid: { color: palette.grid } }, x: { grid: { display: false } } },
            },
        };
    }, [labels, datasets, title, theme]);
    return <canvas ref={canvasRef} id={id} />;
}

function WeeklyChart({ weekly, theme }) {
    const canvasRef = useChart((palette) => {
        if (!Array.isArray(weekly?.weeks)) return null;
        const colors = modelColors();
        const datasets = contract.model_sources
            .filter(key => {
                const series = weekly[`${key}_mae`];
                return Array.isArray(series) && series.some(v => v != null);
            })
            .map(key => ({
                label: `${SOURCE_LABELS[key]} MAE`,
                data: weekly[`${key}_mae`],
                borderColor: colors[key],
                backgroundColor: colors[`${key}Bg`],
                fill: false,
                tension: 0.3,
                pointRadius: 3,
                pointHoverRadius: 5,
                spanGaps: true,
            }));
        return {
            type: "line",
            data: { labels: weekly.weeks.map((w) => `Wk ${w}`), datasets },
            options: {
                responsive: true,
                plugins: {
                    title: { display: true, text: "Weekly MAE Across the Test Season · development backtest (Lower is Better)", color: palette.heading },
                },
                scales: {
                    y: { beginAtZero: true, grid: { color: palette.grid }, title: { display: true, text: "MAE", color: palette.text } },
                    x: { grid: { color: palette.grid } },
                },
            },
        };
    }, [weekly, theme]);
    return <canvas ref={canvasRef} id="weekly-mae-chart" />;
}

export function ModelPerformanceView({ scoring, theme }) {
    const [position, setPosition] = useState("QB");
    const overall = useJSON(`/api/metrics?scoring=${scoring}`);
    const accuracy = useJSON(`/api/weekly_accuracy?scoring=${scoring}`);
    const details = useJSON(`/api/position_details?scoring=${scoring}`);
    const error = overall.error || accuracy.error || details.error;
    const ready = overall.data && accuracy.data && details.data;
    const metrics = ready && overall.data;
    const chartData = useMemo(() => (metrics ? buildPositionChartData(metrics) : null), [metrics]);

    return (
        <section id="view-model-performance" className="view active">
            <div className="section-header">Overall Accuracy (All Positions)</div>
            <div className="metrics-grid">
                {error
                    ? <p className="error-message">Failed to load model metrics.</p>
                    : contract.model_sources.map(key => (
                        <MetricCard key={key} title={METRIC_NAMES[key]} prefix={key.replace(/_/g, "-")} overall={metrics?.[METRIC_NAMES[key]]?.overall} />
                    ))}
            </div>

            <div className="section-header">Position Model Breakdown</div>
            <div className="pos-model-section">
                <PillGroup id="perf-position-filter" options={POSITION_OPTIONS} value={position} onChange={setPosition} />
                <div id="pos-model-detail" className="pos-model-detail">
                    {!error && (
                        <PositionModelDetail pos={position} detail={ready && details.data[position]} scoring={scoring} />
                    )}
                </div>
            </div>

            <div className="section-header">Accuracy by Position</div>
            <div className="charts-row">
                <div className="chart-box">
                    <PositionBarChart
                        id="position-mae-chart"
                        labels={chartData && chartData.positions}
                        datasets={chartData && chartData.maeDatasets}
                        title="MAE by Position (Lower is Better)"
                        theme={theme}
                    />
                </div>
                <div className="chart-box">
                    <PositionBarChart
                        id="position-r2-chart"
                        labels={chartData && chartData.positions}
                        datasets={chartData && chartData.r2Datasets}
                        title={"R² by Position (Higher is Better)"}
                        theme={theme}
                    />
                </div>
            </div>

            <div className="section-header">Weekly error by model · full fantasy points</div>
            <div className="chart-box wide">
                <WeeklyChart weekly={ready && accuracy.data} theme={theme} />
            </div>
        </section>
    );
}

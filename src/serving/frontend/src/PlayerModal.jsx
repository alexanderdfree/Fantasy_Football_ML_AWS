/* Player detail modal: headshot, season stats, weekly actual-vs-predicted
 * trend chart. A /api/player 404 with a row-supplied fallback degrades to a
 * name+headshot card (rookies / backups absent from the backtest cache). */
import { useEffect } from "react";
import { useJSON } from "./hooks/useJSON.js";
import { fmt, sizedHeadshot } from "./lib/format.js";
import { SEASON_FORECASTS } from "./lib/predictionFilters.js";
import { modelColors } from "./lib/chartTheme.js";
import { useChart } from "./hooks/useChart.js";
import { TeamLogo } from "./components/TeamLabel.jsx";

function TrendChart({ weekly, theme, seasonLabel }) {
    const canvasRef = useChart((palette) => {
        const COLORS = modelColors();
        const weeks = weekly.map((w) => `Wk ${w.week}`);
        const datasets = [
            { label: "Actual", data: weekly.map((w) => w.actual), borderColor: COLORS.actual, borderWidth: 2.5, tension: 0.3, pointRadius: 5, pointHoverRadius: 7 },
        ];
        for (const { label, key, source } of SEASON_FORECASTS) {
            const series = weekly.map((w) => (w[key] != null ? w[key] : null));
            if (series.some((v) => v != null)) {
                datasets.push({ label: `${label} Pred`, data: series, borderColor: COLORS[source], borderWidth: 2, borderDash: [6, 3], tension: 0.3, pointRadius: 4, spanGaps: true });
            }
        }
        return {
            type: "line",
            data: { labels: weeks, datasets },
            options: {
                responsive: true,
                // The modal chart lives in a fixed-height container (.modal .chart-box);
                // let the canvas fill it instead of Chart.js's default 2:1 aspect ratio.
                maintainAspectRatio: false,
                plugins: { title: { display: true, text: `${seasonLabel} game log and backtest projections`, color: palette.heading } },
                scales: {
                    y: { beginAtZero: true, grid: { color: palette.grid }, title: { display: true, text: "Fantasy Points", color: palette.text } },
                    x: { grid: { color: palette.grid } },
                },
            },
        };
    }, [weekly, theme, seasonLabel]);
    return <canvas ref={canvasRef} id="player-chart" />;
}

export function PlayerModal({ playerId, fallback, scoring, theme, onClose }) {
    const { data, error } = useJSON(playerId ? `/api/player/${encodeURIComponent(playerId)}?scoring=${scoring}` : null);

    useEffect(() => {
        if (!playerId) return undefined;
        const onKey = (e) => { if (e.key === "Escape") onClose(); };
        const overflow = document.body.style.overflow;
        document.body.style.overflow = "hidden";
        document.addEventListener("keydown", onKey);
        return () => {
            document.removeEventListener("keydown", onKey);
            document.body.style.overflow = overflow;
        };
    }, [playerId, onClose]);

    if (!playerId) return null;

    // Render states: loaded, 404-with-fallback (identity card), failed.
    const useFallback = error?.status === 404 && fallback;
    const identity = data ? {
        name: fallback?.name || data.name,
        position: fallback?.position || data.position,
        team: fallback?.team || data.team,
        headshot: fallback?.headshot || data.headshot,
    } : (useFallback
        ? { name: fallback.name || "—", position: fallback.position, team: fallback.team, headshot: fallback.headshot }
        : error
            ? { name: "Error loading player", position: "", team: "", headshot: null }
            : null);

    const posTeam = identity ? [identity.position, identity.team].filter(Boolean).join(" - ") : "";
    const seasonLabel = data?.season ? String(data.season) : "Historical";
    const note = useFallback ? "No prior-season game log to chart yet." : "";

    return (
        <div id="player-modal" className="modal open" role="dialog" aria-modal="true" aria-labelledby="modal-name" onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
            <div className="modal-content">
                <button type="button" className="modal-close" id="modal-close" aria-label="Close player details" onClick={onClose}>&times;</button>
                <div className="modal-header">
                    {identity?.position === "DST"
                        ? <TeamLogo abbr={identity.team} id="modal-headshot" className="modal-headshot" alt={identity.name || ""} />
                        : identity && identity.headshot
                        ? <img id="modal-headshot" className="modal-headshot" src={sizedHeadshot(identity.headshot, 400)} alt={identity.name || ""} loading="lazy" decoding="async" />
                        : <img id="modal-headshot" className="modal-headshot" alt="" style={{ display: "none" }} />}
                    <div>
                        <h2 id="modal-name">{identity ? identity.name : "Loading…"}</h2>
                        <span id="modal-pos-team" className="modal-pos-team">{posTeam}</span>
                    </div>
                </div>
                <div className="modal-stats">
                    <div className="modal-stat">
                        <span className="modal-stat-label">{seasonLabel} Avg</span>
                        <span className="modal-stat-value" id="modal-avg">{data ? fmt(data.season_avg) : "--"}</span>
                    </div>
                    <div className="modal-stat">
                        <span className="modal-stat-label">{seasonLabel} Total</span>
                        <span className="modal-stat-value" id="modal-total">{data ? fmt(data.season_total) : "--"}</span>
                    </div>
                </div>
                <div className="chart-box">
                    {data && data.weekly && data.weekly.length > 0 && <TrendChart weekly={data.weekly} theme={theme} seasonLabel={seasonLabel} />}
                    {note
                        ? <p id="modal-note" className="modal-note">{note}</p>
                        : <p id="modal-note" className="modal-note hidden"></p>}
                </div>
            </div>
        </div>
    );
}

import { useState } from "react";
import { contract } from "../api-contract.js";
import { PosBadge } from "../components/common.jsx";
import { SHORT_LABELS } from "../lib/predictionFilters.js";
import { pointEquivMultiplier } from "../lib/format.js";
import { PageLink } from "../Navigation.jsx";

// Match the short column labels and the model colors used throughout the tables.
const MODELS = {
    ridge: {
        name: "Ridge regression",
        explanation: "Gives each input, like recent yardage or workload, a weight and adds up the contributions. It penalizes large weights to avoid fitting patterns that may disappear in new games.",
        diagram: (
            <>
                <path d="M5 4v39h80" opacity=".35" />
                <path d="M8 39 82 7" />
                <g fill="currentColor" stroke="none">
                    <circle cx="15" cy="29" r="3" /><circle cx="28" cy="35" r="3" /><circle cx="39" cy="20" r="3" />
                    <circle cx="52" cy="26" r="3" /><circle cx="59" cy="11" r="3" /><circle cx="74" cy="17" r="3" />
                </g>
            </>
        ),
    },
    nn: {
        name: "Neural network",
        explanation: "Learns how factors work together. For example, a receiver’s role can matter more against some opponents. Shared layers feed separate estimates for catches, yards and touchdowns.",
        diagram: (
            <>
                <path d="M10 12 44 6 78 12 44 24 10 12 44 42 78 12M10 36 44 6 78 36 44 24 10 36 44 42 78 36" opacity=".5" />
                {[10, 44, 78].map((x) => (x === 44 ? [6, 24, 42] : [12, 36]).map((y) => (
                    <circle key={`${x}-${y}`} cx={x} cy={y} r="4" fill="currentColor" />
                )))}
            </>
        ),
    },
    attn_nn: {
        name: "Attention neural network",
        explanation: "Looks at past games individually and learns which ones matter for each stat. A game that helps predict catches might carry less weight when predicting touchdowns.",
        diagram: (
            <>
                <path d="M8 37 44 7 80 37M62 37 44 7" opacity=".4" />
                <path d="M26 37 44 7 44 37" strokeWidth="3" />
                <circle cx="44" cy="7" r="5" fill="currentColor" />
                {[0.3, 1, 0.8, 0.45, 0.25].map((opacity, i) => (
                    <rect key={i} x={3 + i * 18} y="35" width="10" height="10" rx="2" opacity={opacity} fill="currentColor" />
                ))}
            </>
        ),
    },
    lgbm: {
        name: "LightGBM",
        explanation: "Builds a series of decision trees for each stat. A tree might split players by workload, then by matchup. Each new tree learns from the errors the earlier trees made.",
        diagram: (
            <>
                <path d="M44 6v9H20v9m24-9h24v9M20 24v9H8v8m12-8h12v8M68 24v9H56v8m12-8h12v8" />
                <circle cx="44" cy="6" r="4" fill="currentColor" />
                <circle cx="20" cy="24" r="4" fill="currentColor" /><circle cx="68" cy="24" r="4" fill="currentColor" />
                {[8, 32, 56, 80].map((x) => <rect key={x} x={x - 4} y="38" width="8" height="7" rx="1" fill="currentColor" />)}
            </>
        ),
    },
};

function ScoringExample() {
    const [catches, setCatches] = useState(5);
    return (
        <section className="scoring-example" aria-labelledby="scoring-example-title">
            <div>
                <h3 id="scoring-example-title">From catches to fantasy points</h3>
                <p>A receiver earns 6 points for 60 yards. Keep the yards fixed and change the number of catches to see how points per reception (PPR) affect the total.</p>
                <label htmlFor="guide-catches">Catches <strong aria-hidden="true">{catches}</strong></label>
                <input id="guide-catches" type="range" min="1" max="10" value={catches}
                    onChange={(event) => setCatches(Number(event.target.value))} />
            </div>
            <dl aria-live="polite">
                {[["standard", "Standard"], ["half_ppr", "Half PPR"], ["ppr", "Full PPR"]].map(([format, label]) => {
                    const weight = pointEquivMultiplier("receptions", format);
                    return (
                        <div key={format}>
                            <dt>{label}</dt>
                            <dd>{(6 + catches * weight).toFixed(1)}<small>{weight} per catch</small></dd>
                        </div>
                    );
                })}
            </dl>
        </section>
    );
}

export function ModelGuideView({ activateView }) {
    return (
        <section id="view-model-guide" className="view active">
            <div className="model-grid">
                {contract.model_sources.map((id) => {
                    const model = MODELS[id];
                    return (
                        <article key={id} className="model-card" style={{ "--series": `var(--model-${id.replace(/_/g, "-")})` }}>
                            <svg width="88" height="48" viewBox="0 0 88 48" fill="none" stroke="currentColor"
                                strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                                {model.diagram}
                            </svg>
                            <span>{SHORT_LABELS[id]}</span>
                            <h3>{model.name}</h3>
                            <p>{model.explanation}</p>
                        </article>
                    );
                })}
            </div>
            <ScoringExample />
            <section className="guide-questions">
                <h3>Reading the tables</h3>
                <details>
                    <summary>Which model determines the default ranking?</summary>
                    <p><PageLink view="homepage" activateView={activateView}>Upcoming projections</PageLink> sorts each player by the first available forecast in the order below.
                        For example, if a player’s first model has no projection, the next one in the list sets the rank.</p>
                    <dl className="guide-rankings">
                        {contract.positions.map((pos) => (
                            <div key={pos}>
                                <dt><PosBadge position={pos} /></dt>
                                <dd>{contract.served_model_chain[pos].map((key) => SHORT_LABELS[key]).join(" → ")}</dd>
                            </div>
                        ))}
                    </dl>
                    <p>Select a column header to sort by a specific model. The Ridge column appears when you filter to K or DST.</p>
                </details>
                <details>
                    <summary>Where do ESPN, Sleeper and NFL.com fit in?</summary>
                    <p>The <PageLink view="season-accuracy" activateView={activateView}>2026 season tracker</PageLink> grades ESPN and Sleeper (RotoWire) forecasts separately.
                        Each covers offensive players and uses its own scoring rules. The 2026 archive has no independent NFL.com forecast.</p>
                    <p>For historical comparisons, <PageLink view="comparison" activateView={activateView}>Models vs experts</PageLink> scores only shared stats on matching player-weeks.
                        The comparison excludes NFL.com on offense because its archived offensive forecasts duplicate RotoWire’s.</p>
                </details>
                <details>
                    <summary>How do I read Err, RMSE, MAE and R²?</summary>
                    <p>In <PageLink view="predictions" activateView={activateView}>Past results</PageLink>, Err is the forecast minus the actual score.
                        A projection of 11 against 9 actual points gives +2. A negative number means the forecast was too low.</p>
                    <p>In <PageLink view="model-performance" activateView={activateView}>Model accuracy</PageLink>, the default metric is RMSE (root mean squared error).
                        It gives larger misses more weight. MAE (mean absolute error) is the average size of a miss. Lower is better for both. R² measures improvement over always predicting the average.
                        Higher is better, and a negative value means the average did better.</p>
                </details>
            </section>
        </section>
    );
}

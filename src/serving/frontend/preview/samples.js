// Only the offline HTML loads this classic script. A file URL can't fetch
// sibling JSON, so keep the small, synthetic examples here. Never fall through
// to a real request, even when the requested report isn't in the preview.
(() => {
    if (!location.hash) history.replaceState(null, "", "#model-guide");
    const labels = { ridge: "Ridge Regression", nn: "Neural Network", attn_nn: "Attention NN", lgbm: "LightGBM" };
    const models = Object.keys(labels);
    const positions = ["QB", "RB", "WR", "TE", "K", "DST"];
    const weeks = [1, 2, 3, 4];
    const receptionPoints = { ppr: 1, half_ppr: 0.5, standard: 0 };
    const keyed = (keys, fn) => Object.fromEntries(keys.map((key, i) => [key, fn(key, i)]));

    function players(scoring, week) {
        return positions.map((position, i) => {
            const catches = [0, 3, 6, 4, 0, 0][i];
            const base = [21, 12, 11, 8, 9, 7][i] + catches * receptionPoints[scoring];
            const points = base + [1.5, -2, 0, 2.5, -1][week - 1];
            return {
                position, week, name: `Sample ${position}`, player_id: `demo-${position}`,
                team: i % 2 ? "East" : "West", opponent: i % 2 ? "West" : "East", is_home: i % 2,
                actual: week === 5 ? null : base + [1, -3, 4, 0][week - 1],
                ridge_pred: points - 0.8, nn_pred: points + 0.4,
                attn_nn_pred: points + 1.2, lgbm_pred: points - 0.3, espn_pred: points,
            };
        });
    }
    const past = keyed(Object.keys(receptionPoints), (format) => weeks.flatMap((week) => players(format, week)));
    const upcoming = keyed(Object.keys(receptionPoints), (format) => players(format, 5));

    // All sample positions use the same offsets. Keep the charts consistent
    // with their four illustrated weeks. No significance tests or verdicts.
    const sources = [...models, "espn"];
    const example = past.ppr.filter((row) => row.position === "QB");
    const average = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
    function measure(rows, model) {
        const mean = average(rows.map((row) => row.actual));
        const variance = average(rows.map((row) => (row.actual - mean) ** 2));
        const misses = rows.map((row) => row[model + "_pred"] - row.actual);
        const mse = average(misses.map((x) => x ** 2));
        return { mae: average(misses.map(Math.abs)), rmse: Math.sqrt(mse), n: misses.length,
            bias: average(misses), r2: variance ? 1 - mse / variance : null };
    }
    function modelMetrics(rows) {
        return keyed(Object.values(labels), (_, i) => ({
            overall: measure(rows, models[i]),
            by_position: positions.map((position) => ({
                position, ...measure(rows.filter((row) => row.position === position), models[i]),
            })),
        }));
    }
    const metrics = keyed(sources, (model) => measure(example, model));
    const weeklyErrors = weeks.map((week) => {
        const rows = past.ppr.filter((row) => row.week === week);
        const scores = keyed(sources, (model) => measure(rows, model));
        return { rmse: keyed(sources, (m) => scores[m].rmse), mae: keyed(sources, (m) => scores[m].mae) };
    });
    const errorFields = (value) => Object.fromEntries(models.flatMap((m) =>
        ["rmse", "mae"].map((metric) => [`${m}_${metric}`, value(m, metric)])));

    const targets = { QB: "passing_yards", RB: "rushing_yards", WR: "receiving_yards",
        TE: "receiving_yards", K: "extra_points", DST: "sacks" };
    const comparison = keyed(positions, () => metrics);
    const releases = [
        { version: "Sample 2", family: "attn_nn", title: "Game history", model: labels.attn_nn,
            summary: "Example of a release that adds game history to the model.", mae: 3, prev_mae: 3.2 },
        { version: "Sample 1", family: "ridge", title: "Initial baseline", model: labels.ridge,
            summary: "Example of a first release for a position.", mae: 3.4 },
    ];
    const wiki = {
        architecture: { name: "Architecture", html: "<h1>Architecture</h1><p>Each position predicts individual NFL stats. Scoring rules turn them into fantasy points.</p>" },
        "expert-comparison": { name: "Expert comparisons", html: "<h1>Expert comparisons</h1><p>Compare the same players, weeks and scoring components across forecast sources.</p>" },
    };

    // Use the same four illustrative weeks as Past results. These are fictional
    // matchups and times, so there is no production artifact identifier.
    function seasonTracker(scoring) {
        const rows = past[scoring].map(row => ({ ...row, sleeper_pred: row.espn_pred + 0.5 }));
        const providers = ["espn", "sleeper", "nflcom"];
        const stats = (group) => keyed(["ALL", ...positions], (position) => {
            const selected = position === "ALL" ? group : group.filter((row) => row.position === position);
            const offense = selected.filter(row => ["QB", "RB", "WR", "TE"].includes(row.position));
            const metrics = (sample, source) => {
                if (!sample.length) return { rmse: null, mae: null, bias: null };
                const { rmse, mae, bias } = measure(sample, source);
                return { rmse, mae, bias };
            };
            return {
                n: selected.length, projected: selected.length,
                models: keyed(models, model => metrics(selected, model)),
                experts: keyed(providers, source => {
                    const sample = source === "nflcom" ? [] : offense;
                    return { n: sample.length, projected: sample.length, ...metrics(sample, source) };
                }),
            };
        });
        return {
            schema_version: 1, season: 2026, scoring, as_of: "2026-10-06T12:00:00Z", summary: stats(rows),
            weeks: weeks.map((week, i) => {
                const date = new Date(Date.UTC(2026, 8, 13 + i * 7)).toISOString().slice(0, 10);
                const group = rows.filter((row) => row.week === week);
                const by_position = stats(group);
                return { week, by_position, games: [{
                    game_id: `sample-${week}`, away_team: "West", home_team: "East",
                    kickoff: `${date}T17:00:00Z`, generated_at: `${date}T16:25:00Z`, published_at: `${date}T16:30:00Z`,
                    completed: true, status: "graded", n: group.length, projected: group.length,
                    experts: keyed(providers, source => {
                        const { n, projected } = by_position.ALL.experts[source];
                        return { n, projected };
                    }),
                    revision: "sample", sha256: null,
                }] };
            }),
        };
    }

    function timeline(group, metric) {
        const selected = group === "k" ? ["K"] : group === "dst" ? ["DST"] : positions.slice(0, 4);
        const coverage = (n) => ({ n, actual_n: n, cohort_n: n, source_n: keyed(sources, () => n) });
        const weekly = weeks.map((week, i) => {
            const scores = weeklyErrors[i][metric];
            return { week, ...coverage(selected.length), ...weeklyErrors[i], edges: keyed(models, (m) => scores.espn - scores[m]) };
        });
        return {
            schema_version: 2, metric, releases, positions: selected, experts: ["espn"], sources,
            model_labels: { ...labels, espn: "ESPN" }, scoring_components: {}, excluded_sources: {},
            weekly,
            summary: {
                ...coverage(selected.length * weeks.length), evaluated_weeks: weeks.length, total_weeks: weeks.length,
                models: keyed(models, (m) => ({
                    rmse: metrics[m].rmse, mae: metrics[m].mae, beat_experts: weekly.filter((w) => w.edges[m] > 0).length, evaluated_weeks: weeks.length,
                })),
            },
        };
    }

    const reports = {
        "/api/snapshot": { scoring: past, weeks, degraded_positions: [] },
        "/api/upcoming_week": {
            available: true, positions, scoring: upcoming, week_label: "Sample week 5",
            freshness: { age_seconds: 0 }, data_quality: { status: "complete" },
        },
        "/api/predictions/breakdown": { unavailable: true, components: [] },
        "/api/weekly_accuracy": {
            weeks, ...errorFields((m, metric) => weeklyErrors.map((week) => week[metric][m])),
        },
        "/api/position_details": keyed(positions, (position) => ({
            label: position, n_features: 2, n_samples_test: weeks.length,
            specific_features: ["prior_games", "home_game"],
            targets: [{ key: targets[position], label: targets[position].replaceAll("_", " ") }],
            target_metrics: { total: errorFields((m, metric) => metrics[m][metric]) },
            architecture: { backbone: [32], head_hidden: 8 },
        })),
        "/api/model_architecture": { positions: keyed(positions, (position) => ({
            backbone_layers: [32], targets: [targets[position]], feature_count: 2, features: { specific: ["prior_games", "home_game"] },
            metadata_note: "Example configuration for the offline preview.",
        })) },
        "/api/comparison": { scoring: "ppr", model_source: "preview", subsets: { all: comparison } },
        "/api/benchmark_history": { rows: [2, 1].map((run) => ({
            run_id: `sample-${run}`, git_hash: `sample-${run}`, timestamp: `2025-09-0${run}T12:00:00`,
            positions, total_elapsed_sec: 60,
            ...keyed(models, (m) => positions.map((position) => ({ position, mae: metrics[m].mae + run, rmse: metrics[m].rmse + run }))),
        })) },
        "/api/wiki/index": Object.entries(wiki).map(([slug, doc]) => ({ slug, name: doc.name, group: "Sample documentation" })),
        ...Object.fromEntries(Object.entries(wiki).map(([slug, doc]) => ["/api/wiki/" + slug, doc])),
    };

    window.fetch = async (url) => {
        // Parse only. A Windows file URL would prepend the drive to /api/.
        const { pathname, searchParams } = new URL(url, "http://localhost");
        let body = reports[pathname];
        if (pathname === "/api/metrics") body = modelMetrics(past[searchParams.get("scoring") || "ppr"]);
        if (pathname === "/api/season_accuracy") body = seasonTracker(searchParams.get("scoring") || "ppr");
        if (pathname === "/api/timeline") body = timeline(searchParams.get("group"), searchParams.get("metric") || "rmse");
        if (pathname.startsWith("/api/player/")) {
            const rows = past[searchParams.get("scoring") || "ppr"];
            const weekly = rows.filter((row) => row.player_id === pathname.split("/").pop());
            const total = weekly.reduce((sum, row) => sum + row.actual, 0);
            if (weekly.length) body = { ...weekly[0], weekly, season_total: total, season_avg: total / weekly.length };
        }
        return new Response(JSON.stringify(body ?? {}), {
            status: body ? 200 : 404, headers: { "Content-Type": "application/json" },
        });
    };
})();

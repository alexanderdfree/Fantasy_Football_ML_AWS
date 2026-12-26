import SwiftUI

/// Model Performance — overall metric cards, MAE/R²-by-position bars, weekly MAE
/// line, and a per-position target breakdown.
struct PerformanceView: View {
    @Environment(AppState.self) private var app
    @State private var metrics = EndpointStore<MetricsResponse>()
    @State private var weekly = EndpointStore<WeeklyAccuracy>()
    @State private var details = EndpointStore<PositionDetailsResponse>()
    @State private var perfPosition: Position = .qb

    var body: some View {
        ScrollView {
            VStack(spacing: FFSpacing.lg) {
                LoadStateView(state: metrics.state, retry: { Task { await load(refresh: true) } }) { metrics in
                    VStack(spacing: FFSpacing.lg) {
                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: FFSpacing.md) {
                            ForEach(PredictionModel.allCases) { model in
                                MetricCard(model: model, overall: metrics[model.metricsDisplayName]?.overall)
                            }
                        }
                        Card { PositionMetricBarChart(metrics: metrics, metric: .mae, title: "MAE by Position", caption: "Lower is better") }
                        Card { PositionMetricBarChart(metrics: metrics, metric: .r2, title: "R² by Position", caption: "Higher is better") }
                        ModelLegend()
                    }
                }

                if let weekly = weekly.state.value {
                    Card { WeeklyMaeLineChart(weekly: weekly) }
                }

                if let details = details.state.value {
                    PositionBreakdownCard(
                        details: details,
                        position: $perfPosition,
                        scoring: app.scoring,
                        selectedModel: app.selectedModel
                    )
                }
            }
            .padding(FFSpacing.lg)
        }
        .background(FFColor.bgPrimary)
        .navigationTitle("Accuracy")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                ModelDisplayMenu()
                ScoringMenu()
            }
        }
        .task(id: app.scoring) { await load() }
        .refreshable { await load(refresh: true) }
    }

    // Each chart can render as soon as its own request finishes.
    private func load(refresh: Bool = false) async {
        let scoring = app.scoring
        async let overall: Void = metrics.load(.metrics(scoring), refresh: refresh)
        async let series: Void = weekly.load(.weeklyAccuracy(scoring), refresh: refresh)
        async let targets: Void = details.load(.positionDetails(scoring), refresh: refresh)
        _ = await (overall, series, targets)
    }
}

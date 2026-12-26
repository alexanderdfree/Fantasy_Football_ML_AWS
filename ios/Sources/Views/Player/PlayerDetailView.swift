import SwiftUI

/// Pushed player screen — headshot/header, season avg/total, weekly Actual-vs-
/// predicted chart, and (when a week is known) the per-stat breakdown.
struct PlayerDetailView: View {
    let route: PlayerRoute
    @Environment(AppState.self) private var app
    @State private var detail = EndpointStore<PlayerDetail>()
    @State private var breakdown = EndpointStore<Breakdown>()

    var body: some View {
        ScrollView {
            LoadStateView(state: detail.state, retry: { Task { await reload() } }) { detail in
                VStack(spacing: FFSpacing.lg) {
                    header(detail)
                    HStack(spacing: FFSpacing.md) {
                        StatCard(title: "Season Avg", value: Fmt.num(detail.seasonAvg))
                        StatCard(title: "Season Total", value: Fmt.num(detail.seasonTotal))
                    }
                    Card {
                        VStack(alignment: .leading, spacing: FFSpacing.md) {
                            SectionLabel(text: "Weekly Fantasy Points")
                            PlayerWeeklyChart(weekly: detail.weekly)
                            ModelLegend(includeActual: true)
                        }
                    }
                    breakdownCard
                }
                .padding(FFSpacing.lg)
            }
        }
        .background(FFColor.bgPrimary)
        .navigationTitle(route.name ?? "Player")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar { ToolbarItem(placement: .topBarTrailing) { ScoringMenu() } }
        .task(id: app.scoring) { await reload() }
    }

    private func header(_ detail: PlayerDetail) -> some View {
        HStack(spacing: FFSpacing.md) {
            Headshot(name: detail.name, position: detail.position, size: 64)
            VStack(alignment: .leading, spacing: 4) {
                Text(detail.name).font(.title2.weight(.bold)).foregroundStyle(FFColor.textPrimary)
                HStack(spacing: 6) {
                    PositionBadge(position: detail.position, size: .caption)
                    Text(detail.team).font(.subheadline).foregroundStyle(FFColor.textSecondary)
                }
            }
            Spacer()
        }
    }

    @ViewBuilder
    private var breakdownCard: some View {
        if let week = route.week {
            Card {
                VStack(alignment: .leading, spacing: FFSpacing.md) {
                    SectionLabel(text: "Week \(week) Breakdown")
                    switch breakdown.state {
                    case .loading:
                        ProgressView().tint(FFColor.accent).frame(maxWidth: .infinity)
                    case let .loaded(breakdown):
                        BreakdownTable(breakdown: breakdown, selectedModel: app.selectedModel)
                    case let .failed(error):
                        Text(error.localizedDescription).font(.caption).foregroundStyle(FFColor.textSecondary)
                    }
                }
            }
        }
    }

    private func reload() async {
        await detail.load(.player(id: route.playerID, scoring: app.scoring), refresh: true)
        if let week = route.week {
            await breakdown.load(.breakdown(playerID: route.playerID, week: week))
        }
    }
}

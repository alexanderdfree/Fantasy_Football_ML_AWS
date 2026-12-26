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
            if case .failed(APIError.http(404)) = detail.state,
               let team = route.liveTeam, let position = route.livePosition {
                VStack(alignment: .leading, spacing: FFSpacing.lg) {
                    header(name: route.name ?? "Player", position: position, team: team)
                    Text("No prior-season game log to chart yet.").foregroundStyle(FFColor.textSecondary)
                }
                .padding(FFSpacing.lg)
            } else {
                historicalDetail
            }
        }
        .background(FFColor.bgPrimary)
        .navigationTitle(route.name ?? "Player")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar { ToolbarItem(placement: .topBarTrailing) { ScoringMenu() } }
        .task(id: app.scoring) { await reload() }
    }

    private var historicalDetail: some View {
        LoadStateView(state: detail.state, retry: { Task { await reload() } }) { detail in
            let season = detail.season.map { String($0) } ?? "Historical"
            VStack(spacing: FFSpacing.lg) {
                header(name: route.name ?? detail.name, position: route.livePosition ?? detail.position,
                       team: route.liveTeam ?? detail.team)
                HStack(spacing: FFSpacing.md) {
                    StatCard(title: "\(season) Avg", value: Fmt.num(detail.seasonAvg))
                    StatCard(title: "\(season) Total", value: Fmt.num(detail.seasonTotal))
                }
                Card {
                    VStack(alignment: .leading, spacing: FFSpacing.md) {
                        SectionLabel(text: "\(season) game log and backtest projections")
                        PlayerWeeklyChart(weekly: detail.weekly)
                        ModelLegend(includeActual: true)
                    }
                }
                breakdownCard
            }
            .padding(FFSpacing.lg)
        }
    }

    private func header(name: String, position: String, team: String) -> some View {
        HStack(spacing: FFSpacing.md) {
            Headshot(name: name, position: position, size: 64)
            VStack(alignment: .leading, spacing: 4) {
                Text(name).font(.title2.weight(.bold)).foregroundStyle(FFColor.textPrimary)
                HStack(spacing: 6) {
                    PositionBadge(position: position, size: .caption)
                    Text(team).font(.subheadline).foregroundStyle(FFColor.textSecondary)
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

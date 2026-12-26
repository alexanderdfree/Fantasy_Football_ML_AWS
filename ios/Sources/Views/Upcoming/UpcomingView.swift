import SwiftUI

/// The hero tab: next unplayed week's projected slate (skill positions only).
struct UpcomingView: View {
    @Environment(AppState.self) private var app
    @State private var store = EndpointStore<UpcomingWeek>()
    @State private var position: Position? = nil
    @State private var search = ""

    var body: some View {
        content
            .navigationTitle("Next Week")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    if case let .ready(week) = store.upcomingState, let label = week.weekLabel {
                        Text(label).font(.headline).foregroundStyle(FFColor.textPrimary)
                    }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    ModelDisplayMenu()
                    ScoringMenu()
                }
            }
            .searchable(text: $search, placement: .navigationBarDrawer(displayMode: .automatic), prompt: "Search players")
            .task {
                if case .loading = store.state { await store.load(.upcomingWeek, refresh: true) }
            }
            .refreshable { await store.load(.upcomingWeek, refresh: true) }
    }

    @ViewBuilder
    private var content: some View {
        switch store.upcomingState {
        case .loading:
            SkeletonList()
        case .warming:
            EmptyStateView(
                icon: "hourglass",
                title: "Building this week's projections…",
                message: "Check back in a minute.",
                retry: { Task { await store.load(.upcomingWeek, refresh: true) } }
            )
        case let .offseason(message):
            EmptyStateView(
                icon: "calendar",
                title: "No upcoming games",
                message: message,
                retry: { Task { await store.load(.upcomingWeek, refresh: true) } }
            )
        case let .failed(message):
            EmptyStateView(
                icon: "wifi.exclamationmark",
                title: "Couldn't load projections",
                message: message,
                retry: { Task { await store.load(.upcomingWeek, refresh: true) } }
            )
        case let .ready(week):
            readyList(week)
        }
    }

    private func readyList(_ week: UpcomingWeek) -> some View {
        let rows = filteredSorted(week.players(app.scoring))
        return List {
            if let degraded = week.degradedPositions, !degraded.isEmpty {
                DegradedBanner(positions: degraded)
                    .listRowInsets(EdgeInsets(top: 4, leading: FFSpacing.lg, bottom: 4, trailing: FFSpacing.lg))
                    .listRowBackground(Color.clear)
            }
            if let updated = Fmt.relativeTime(fromISO: week.generatedAt) {
                Text("Updated \(updated) · \(rows.count) player\(rows.count == 1 ? "" : "s")")
                    .font(.caption)
                    .foregroundStyle(FFColor.textMuted)
                    .listRowBackground(Color.clear)
            }
            ForEach(rows) { player in
                NavigationLink(value: PlayerRoute(playerID: player.playerID, name: player.name)) {
                    UpcomingPlayerCard(player: player, selectedModel: app.selectedModel)
                }
                .listRowBackground(FFColor.bgSecondary)
            }
            if rows.isEmpty {
                Text("No players match your filters.")
                    .font(.subheadline)
                    .foregroundStyle(FFColor.textSecondary)
                    .listRowBackground(Color.clear)
            }
        }
        .listStyle(.plain)
        .ffScreenBackground()
        .safeAreaInset(edge: .top) {
            VStack(spacing: 0) {
                PositionPills(selection: $position, disabled: [.k, .dst])
                Divider().overlay(FFColor.border)
            }
            .background(FFColor.bgPrimary)
        }
    }

    private func filteredSorted(_ players: [UpcomingPlayer]) -> [UpcomingPlayer] {
        players
            .filter { p in
                (position == nil || p.position == position?.rawValue)
                    && (search.isEmpty || p.name.localizedCaseInsensitiveContains(search))
            }
            .sorted { a, b in
                switch (a.bestProjection, b.bestProjection) {
                case let (x?, y?): return x > y
                case (nil, _): return false
                case (_, nil): return true
                }
            }
    }
}

enum UpcomingScreenState {
    case loading
    case warming
    case offseason(String)
    case ready(UpcomingWeek)
    case failed(String)
}

extension EndpointStore where Response == UpcomingWeek {
    var upcomingState: UpcomingScreenState {
        switch state {
        case .loading: return .loading
        case .failed(APIError.http(503)): return .warming
        case let .failed(error): return .failed(error.localizedDescription)
        case let .loaded(week):
            if week.available == false { return .offseason(Self.reasonMessage(week.reason)) }
            if week.status == "warming" || week.scoring == nil { return .warming }
            return .ready(week)
        }
    }

    private static func reasonMessage(_ reason: String?) -> String {
        switch reason {
        case "offseason": return "Live projections resume when the next slate is posted."
        case "no_slate": return "No games are scheduled for the upcoming week yet."
        case "no_roster": return "Rosters for the upcoming week aren't available yet."
        default: return "No upcoming games scheduled right now."
        }
    }
}

import SwiftUI

/// Keep the minute ticks for kickoff and freshness, with extra ticks when
/// named kicker guidance expires while a network refresh is still pending.
struct UpcomingSchedule: TimelineSchedule {
    let kickerExpirations: [Date]

    func entries(from startDate: Date, mode: Mode) -> some Sequence<Date> {
        sequence(first: startDate) { previous in
            let minutes = floor(previous.timeIntervalSinceReferenceDate / 60)
            let nextMinute = Date(timeIntervalSinceReferenceDate: (minutes + 1) * 60)
            return kickerExpirations.first { $0 > previous && $0 < nextMinute } ?? nextMinute
        }
    }
}

/// Upcoming projections for the positions available in this update.
struct UpcomingView: View {
    @Environment(AppState.self) private var app
    @Environment(\.scenePhase) private var scenePhase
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
            .task(id: scenePhase) {
                guard scenePhase == .active else { return }
                while !Task.isCancelled {
                    await store.refreshProjections()
                    let retry = store.refreshFailed || store.state.value?.available == nil
                    do { try await Task.sleep(for: .seconds(retry ? 30 : 60)) }
                    catch { return }
                }
            }
            .refreshable { await store.refreshProjections() }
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
                retry: { Task { await store.refreshProjections() } }
            )
        case let .offseason(message):
            EmptyStateView(
                icon: "calendar",
                title: "No upcoming games",
                message: message,
                retry: { Task { await store.refreshProjections() } }
            )
        case let .failed(message):
            EmptyStateView(
                icon: "wifi.exclamationmark",
                title: "Couldn't load projections",
                message: message,
                retry: { Task { await store.refreshProjections() } }
            )
        case let .ready(week):
            TimelineView(UpcomingSchedule(kickerExpirations: week.kickerExpirations)) { _ in
                readyList(week, now: Date())
            }
        }
    }

    private func readyList(_ week: UpcomingWeek, now: Date) -> some View {
        let slate = week.slate(app.scoring, now: now)
        let rows = filteredSorted(slate.players)
        let unavailable = slate.disabledPositions
        let warnings = week.warnings(receivedAt: store.receivedAt, now: now, startedTeams: slate.startedTeams)
        return List {
            if store.refreshFailed {
                Text("Refresh failed. Showing the last available projections. Kickoffs and inactive lists may have changed.")
                    .font(.caption).foregroundStyle(FFColor.yellow)
            }
            if !warnings.isEmpty {
                Text(warnings.joined(separator: "\n"))
                    .font(.caption).foregroundStyle(FFColor.yellow)
                    .listRowBackground(FFColor.yellowDim)
            }
            if slate.allStarted {
                Text("All games in this update have reached kickoff. Checking for the next slate automatically…")
                    .foregroundStyle(FFColor.textSecondary)
            } else if !slate.startedTeams.isEmpty {
                Text("Games that reached scheduled kickoff are hidden.")
                    .font(.caption).foregroundStyle(FFColor.textSecondary)
            }
            if let degraded = week.degradedPositions, !degraded.isEmpty {
                DegradedBanner(positions: degraded)
                    .listRowInsets(EdgeInsets(top: 4, leading: FFSpacing.lg, bottom: 4, trailing: FFSpacing.lg))
                    .listRowBackground(Color.clear)
            }
            if let updated = Fmt.relativeTime(fromISO: week.generatedAt, now: now) {
                Text("Updated \(updated) · \(rows.count) player\(rows.count == 1 ? "" : "s")")
                    .font(.caption)
                    .foregroundStyle(FFColor.textMuted)
                    .listRowBackground(Color.clear)
            }
            ForEach(rows) { player in
                NavigationLink(value: PlayerRoute(playerID: player.playerID, name: player.name,
                                                   liveTeam: player.team, livePosition: player.position)) {
                    UpcomingPlayerCard(player: player, selectedModel: app.selectedModel)
                }
                .listRowBackground(FFColor.bgSecondary)
            }
            if rows.isEmpty && !slate.allStarted {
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
                PositionPills(selection: $position, disabled: unavailable)
                    .onChange(of: unavailable, initial: true) {
                        if let selected = position, unavailable.contains(selected) { position = nil }
                    }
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
    func refreshProjections() async {
        await load(.upcomingWeek, refresh: true, preserveLoaded: state.value?.available == true)
    }

    var upcomingState: UpcomingScreenState {
        switch state {
        case .loading: return .loading
        case .failed(APIError.http(503)): return .warming
        case let .failed(error): return .failed(error.localizedDescription)
        case let .loaded(week):
            if week.available == false {
                guard week.reason == "offseason" else { return .failed(Self.reasonMessage(week.reason)) }
                let message = [Self.reasonMessage(week.reason)] + week.warnings(receivedAt: receivedAt)
                return .offseason(message.joined(separator: "\n"))
            }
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

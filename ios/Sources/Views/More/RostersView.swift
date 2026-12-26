import SwiftUI

struct RostersView: View {
    @State private var store = EndpointStore<RosterDirectory>()
    @State private var lastGood: RosterDirectory?
    @State private var team = ""
    @State private var position = ""
    @State private var search = ""

    var body: some View {
        Group {
            if let directory = store.state.value ?? lastGood {
                rosterList(directory)
            } else if case .failed = store.state {
                EmptyStateView(
                    icon: "person.3",
                    title: "NFL rosters are unavailable",
                    message: "Try again in a minute.",
                    retry: { Task { await refresh() } }
                )
            } else {
                SkeletonList()
            }
        }
        .navigationTitle("NFL Rosters")
        .navigationBarTitleDisplayMode(.inline)
        .searchable(text: $search, prompt: "Player, team or position")
        .task { await refresh() }
        .refreshable { await refresh() }
    }

    private func refresh() async {
        await store.load(.rosters, refresh: true)
        if let updated = store.state.value { lastGood = updated }
    }

    private func rosterList(_ directory: RosterDirectory) -> some View {
        let rows = directory.matching(search: search, team: team, position: position)
        return List {
            Section {
                VStack(alignment: .leading, spacing: FFSpacing.xs) {
                    Text("\(String(directory.season)) Week \(directory.week) · \(directory.teams.count) teams")
                    Text("Updated \(Fmt.historyTimestamp(directory.asOf)) UTC")
                    if directory.stale {
                        Text("These rosters are out of date.").foregroundStyle(FFColor.yellow)
                    } else if case .failed = store.state {
                        Text("Refresh failed. Showing the last available rosters.").foregroundStyle(FFColor.yellow)
                    } else if directory.refreshFailed {
                        Text("The latest roster update failed.").foregroundStyle(FFColor.yellow)
                    }
                    if directory.unmapped > 0 {
                        Text("\(directory.unmapped) without a verified NFL ID")
                    }
                }
                .font(.subheadline)
                .foregroundStyle(FFColor.textSecondary)
                Picker("Team", selection: $team) {
                    Text("All teams").tag("")
                    ForEach(directory.teams, id: \.self) { Text($0).tag($0) }
                }
                Picker("Position", selection: $position) {
                    Text("All positions").tag("")
                    ForEach(directory.positions, id: \.self) { Text($0).tag($0) }
                }
            }
            .listRowBackground(FFColor.bgSecondary)

            Section("\(rows.count) of \(directory.players.count) players") {
                if rows.isEmpty { Text("No players match your filters.") }
                ForEach(rows) { player in
                    VStack(alignment: .leading, spacing: FFSpacing.xs) {
                        Text(player.name).font(.headline)
                        Text("\(player.team) · \(player.position) · \(player.details)")
                            .font(.subheadline)
                            .foregroundStyle(FFColor.textSecondary)
                    }
                }
            }
            .listRowBackground(FFColor.bgSecondary)
        }
        .ffScreenBackground()
    }
}

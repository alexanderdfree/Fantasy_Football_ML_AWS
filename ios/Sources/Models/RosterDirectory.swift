import Foundation

struct RosterFeature: Decodable {
    let enabled: Bool?
    enum CodingKeys: String, CodingKey {
        case enabled = "rosters_enabled"
    }
}

/// An NFL listing can lack a verified GSIS ID or have no fantasy projection.
struct RosterDirectory: Decodable, Sendable {
    let releaseID: String
    let asOf: String
    let season: Int
    let week: Int
    let stale: Bool
    let refreshFailed: Bool
    let players: [RosterPlayer]

    enum CodingKeys: String, CodingKey {
        case season, week, stale, players
        case releaseID = "release_id"
        case asOf = "as_of"
        case refreshFailed = "refresh_failed"
    }

    var teams: [String] { Set(players.map(\.team)).sorted() }
    var positions: [String] { Set(players.map(\.position)).sorted() }
    var unmapped: Int { players.filter { $0.playerID == nil }.count }

    func matching(search: String, team: String, position: String) -> [RosterPlayer] {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return players.filter { player in
            (team.isEmpty || player.team == team) && (position.isEmpty || player.position == position)
                && (query.isEmpty || "\(player.name) \(player.team) \(player.position)".localizedCaseInsensitiveContains(query))
        }.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }
}

struct RosterPlayer: Decodable, Sendable, Identifiable {
    let espnID: String
    let playerID: String?
    let team: String
    let position: String
    let name: String
    let status: String
    let inactive: Bool?
    let depthRank: Double?
    let injuryStatus: String?

    var id: String { "\(team)-\(espnID)" }
    var details: String {
        let group = status.replacingOccurrences(of: "([a-z])([A-Z])", with: "$1 $2", options: .regularExpression)
        var parts = [group.capitalized]
        if let depthRank { parts.append("Depth \(depthRank.formatted())") }
        if let injuryStatus { parts.append(injuryStatus) }
        if inactive == true { parts.append("Game-day inactive") }
        return parts.joined(separator: " · ")
    }

    enum CodingKeys: String, CodingKey {
        case team, position, name, status, inactive
        case espnID = "espn_id"
        case playerID = "player_id"
        case depthRank = "depth_rank"
        case injuryStatus = "injury_status"
    }
}

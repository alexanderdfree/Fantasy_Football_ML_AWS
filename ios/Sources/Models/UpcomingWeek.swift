import Foundation

/// `/api/upcoming_week` artifact. Three shapes, all decoded by this one struct:
///   - available: `{available:true, week_label, scoring:{ppr:[…],…}, …}`
///   - offseason: `{available:false, reason:"offseason"|"no_slate"|"no_roster"}`
///   - warming:   `{status:"warming"}` (HTTP 503 — artifact not built yet)
struct UpcomingWeek: Codable, Sendable {
    let available: Bool?
    let reason: String?
    let status: String?
    let season: Int?
    let week: Int?
    let weekLabel: String?
    let generatedAt: String?
    let degradedPositions: [String]?
    let freshness: Freshness?
    let dataQuality: Quality?
    let sourceStatus: SourceStatus?
    let gameday: Gameday?
    let games: [Game]?
    let scoring: [String: [UpcomingPlayer]]?

    struct Freshness: Codable, Sendable {
        let status: String?
        let reason: String?
        let age: Double?
        let maximum: Double?
        enum CodingKeys: String, CodingKey {
            case status, reason
            case age = "age_seconds"
            case maximum = "max_age_seconds"
        }
    }

    struct Quality: Codable, Sendable {
        struct Issue: Codable, Sendable {
            let source: String?
            let kind: String?
            let team: String?
            let message: String?
            let retrievedAt: String?
            enum CodingKeys: String, CodingKey {
                case source, kind, team, message
                case retrievedAt = "retrieved_at"
            }
        }
        let status: String?
        let issues: [Issue]?
        let notes: [Issue]?
    }

    struct SourceStatus: Codable, Sendable {
        let missingKickerTeams: [String]?
        enum CodingKeys: String, CodingKey {
            case missingKickerTeams = "missing_kicker_teams"
        }
    }

    struct Gameday: Codable, Sendable {
        let startedTeams: [String]?
        let allStarted: Bool?
        enum CodingKeys: String, CodingKey {
            case startedTeams = "started_teams"
            case allStarted = "all_started"
        }
    }

    struct Game: Codable, Sendable {
        let homeTeam: String?
        let awayTeam: String?
        let kickoff: String?
        enum CodingKeys: String, CodingKey {
            case homeTeam = "home_team"
            case awayTeam = "away_team"
            case kickoff
        }
    }

    struct Slate {
        let players: [UpcomingPlayer]
        let startedTeams: Set<String>
        let allStarted: Bool

        var disabledPositions: Set<Position> {
            let available = players.compactMap { Position(rawValue: $0.position) }
            return Set(Position.allCases).subtracting(available)
        }
    }

    /// A cached response can cross kickoff during a slow or failed refresh.
    /// Keep the server's decisions and leave unknown start times visible.
    func slate(_ format: ScoringFormat, now: Date) -> Slate {
        var scheduled = Set<String>()
        var elapsed = Set<String>()
        for game in games ?? [] {
            guard let home = game.homeTeam, let away = game.awayTeam,
                  !home.isEmpty, !away.isEmpty, home != away,
                  let kickoff = Fmt.kickoffDate(game.kickoff) else { continue }
            for team in [home, away] {
                // A team listed in two games has no unambiguous local kickoff.
                if !scheduled.insert(team).inserted { elapsed.remove(team) }
                else if kickoff <= now { elapsed.insert(team) }
            }
        }
        let started = elapsed.union(gameday?.startedTeams ?? [])
        let rows = scoring?[format.rawValue] ?? []
        let remaining = gameday?.allStarted == true ? [] : rows.filter { !started.contains($0.team) }
        return Slate(players: remaining, startedTeams: started,
                     allStarted: gameday?.allStarted == true || (!rows.isEmpty && remaining.isEmpty))
    }

    private static let chartLifetime: TimeInterval = 14_400

    var kickerExpirations: [Date] {
        // The observation is still valid at exactly four hours. Wake on the
        // first millisecond after that boundary, as on the web board.
        (dataQuality?.notes ?? []).compactMap { note in
            guard note.source == "kicker_role", let date = Fmt.kickoffDate(note.retrievedAt) else { return nil }
            return date.addingTimeInterval(Self.chartLifetime + 0.001)
        }.sorted()
    }

    func warnings(receivedAt: Date?, now: Date = Date(), startedTeams: Set<String> = []) -> [String] {
        var messages = [String]()
        let elapsed = receivedAt.map { max(0, now.timeIntervalSince($0)) } ?? 0
        let age = freshness?.age.map { $0 + elapsed } ?? Fmt.isoDate(generatedAt).map { now.timeIntervalSince($0) }
        let maximum = freshness?.maximum ?? 14_400
        if freshness?.status == "stale" || (age ?? 0) > maximum {
            messages.append("These projections are out of date. Injuries, lineups and matchups may have changed.")
        } else if age == nil || (age ?? 0) < 0 || (freshness?.status == "unavailable" && freshness?.reason != "offseason") {
            messages.append("Projection freshness could not be verified.")
        }
        guard available == true else { return messages }
        let started = startedTeams.union(gameday?.startedTeams ?? [])
        if dataQuality?.status == "degraded" {
            let issues = dataQuality?.issues ?? []
            if !issues.contains(where: { $0.message != nil }) {
                messages.append("Some source data is missing or incomplete.")
            }
            for issue in issues {
                if issue.source == "weather", issue.kind == "pending",
                   let team = issue.team, started.contains(team) { continue }
                if let message = issue.message { messages.append(message) }
            }
        } else if dataQuality?.status != "complete" {
            messages.append("Source coverage has not been verified for this update.")
        }
        // A retained response can outlive the club chart's four-hour window.
        for note in dataQuality?.notes ?? [] where note.source == "kicker_role" {
            guard let team = note.team, !started.contains(team) else { continue }
            if let observed = Fmt.kickoffDate(note.retrievedAt),
               (-300...Self.chartLifetime).contains(now.timeIntervalSince(observed)),
               let message = note.message, !message.isEmpty {
                messages.append(message)
            } else {
                messages.append("Multiple kickers are eligible for \(team). The starting role is uncertain.")
            }
        }
        let teams = (sourceStatus?.missingKickerTeams ?? []).filter { !started.contains($0) }
        if !teams.isEmpty {
            messages.append("No active kicker available for \(teams.joined(separator: ", ")).")
        }
        return messages
    }

    enum CodingKeys: String, CodingKey {
        case available, reason, status, season, week, scoring, freshness, gameday, games
        case dataQuality = "data_quality"
        case sourceStatus = "source_status"
        case weekLabel = "week_label"
        case generatedAt = "generated_at"
        case degradedPositions = "degraded_positions"
    }
}

struct UpcomingPlayer: Codable, Identifiable, Sendable {
    let playerID: String
    let name: String
    let position: String
    let team: String
    let opponent: String?
    let isHome: Int?
    let spreadLine: Double?
    let totalLine: Double?
    let impliedTeamTotal: Double?
    let ridgePred: Double?
    let nnPred: Double?
    let attnNNPred: Double?
    let lgbmPred: Double?

    var id: String { playerID }

    func prediction(for model: PredictionModel) -> Double? {
        switch model {
        case .ridge: return ridgePred
        case .nn: return nnPred
        case .attnNN: return attnNNPred
        case .lgbm: return lgbmPred
        }
    }

    /// Default sort key: the first available projection in this position's
    /// served-model chain, the same chain the web board ranks by and the
    /// Comparison tab's verdict grades (`ServedModelChain`).
    var bestProjection: Double? {
        for model in ServedModelChain.chain(for: position) {
            if let value = prediction(for: model) { return value }
        }
        return nil
    }

    var matchupLabel: String {
        guard let opponent, !opponent.isEmpty else { return "—" }
        return isHome == 1 ? "vs \(opponent)" : "@ \(opponent)"
    }

    enum CodingKeys: String, CodingKey {
        case name, position, team, opponent
        case playerID = "player_id"
        case isHome = "is_home"
        case spreadLine = "spread_line"
        case totalLine = "total_line"
        case impliedTeamTotal = "implied_team_total"
        case ridgePred = "ridge_pred"
        case nnPred = "nn_pred"
        case attnNNPred = "attn_nn_pred"
        case lgbmPred = "lgbm_pred"
    }
}

/// Per-position head selection (ADR-0003): the model the Next Week board ranks
/// first, then the fallbacks used when that forecast is missing. Mirrors
/// `SERVED_MODEL_CHAIN` in `src/contracts/api.py`; the Comparison payload's
/// `served_model` names each chain's first entry and `DecodingTests` pins the two
/// in step, so a chain change lands on the web board, the tab and this board.
enum ServedModelChain {
    static let chains: [String: [PredictionModel]] = [
        "QB": [.attnNN, .lgbm, .nn],
        "RB": [.lgbm, .attnNN, .nn],
        "WR": [.lgbm, .attnNN, .nn],
        "TE": [.attnNN, .lgbm, .nn],
        "K": [.ridge, .attnNN, .lgbm, .nn],
        "DST": [.attnNN, .lgbm, .nn],
    ]
    private static let fallback: [PredictionModel] = [.attnNN, .lgbm, .nn]

    static func chain(for position: String) -> [PredictionModel] {
        chains[position.uppercased()] ?? fallback
    }
}

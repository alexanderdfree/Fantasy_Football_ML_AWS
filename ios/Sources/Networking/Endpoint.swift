import Foundation

/// A typed API endpoint: a path (relative to the host root) plus query items.
struct Endpoint: Equatable {
    let path: String
    var query: [URLQueryItem] = []

    func url(base: URL) -> URL? {
        var comps = URLComponents(string: base.absoluteString + "/" + path)
        if !query.isEmpty { comps?.queryItems = query }
        return comps?.url
    }

    private static func scoring(_ s: ScoringFormat) -> [URLQueryItem] {
        [URLQueryItem(name: "scoring", value: s.rawValue)]
    }

    private static func encodePath(_ raw: String) -> String {
        raw.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? raw
    }

    // MARK: Static routes
    static let contract = Endpoint(path: "api/contract")
    static let rosters = Endpoint(path: "api/rosters")
    static let snapshot = Endpoint(path: "api/snapshot")
    static let upcomingWeek = Endpoint(path: "api/upcoming_week")
    static let modelArchitecture = Endpoint(path: "api/model_architecture")
    static let comparison = Endpoint(path: "api/comparison")
    static let benchmarkHistory = Endpoint(path: "api/benchmark_history")
    static let wikiIndex = Endpoint(path: "api/wiki/index")

    // MARK: Parameterized routes
    // Leaders filters and sorts the full response locally.
    static func predictions(_ s: ScoringFormat) -> Endpoint {
        Endpoint(path: "api/predictions", query: scoring(s))
    }

    static func player(id: String, scoring: ScoringFormat) -> Endpoint {
        Endpoint(path: "api/player/\(encodePath(id))", query: Self.scoring(scoring))
    }

    static func breakdown(playerID: String, week: Int) -> Endpoint {
        Endpoint(path: "api/predictions/breakdown", query: [
            URLQueryItem(name: "player_id", value: playerID),
            URLQueryItem(name: "week", value: String(week)),
        ])
    }

    static func metrics(_ s: ScoringFormat) -> Endpoint {
        Endpoint(path: "api/metrics", query: scoring(s))
    }

    static func weeklyAccuracy(_ s: ScoringFormat) -> Endpoint {
        Endpoint(path: "api/weekly_accuracy", query: scoring(s))
    }

    static func positionDetails(_ s: ScoringFormat) -> Endpoint {
        Endpoint(path: "api/position_details", query: scoring(s))
    }

    static func wikiDoc(slug: String) -> Endpoint {
        Endpoint(path: "api/wiki/\(encodePath(slug))")
    }
}

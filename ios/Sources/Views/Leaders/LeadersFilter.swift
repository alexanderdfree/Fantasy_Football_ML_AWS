import Foundation

/// Filter + sort state for Season Leaders. Pure client-side transforms over the
/// already-fetched rows (ports getFilteredPlayers / sortValue from app.js,
/// including the `*_err = pred − actual` sort keys and min-projected-points).
struct LeadersFilter {
    var position: Position?
    var week: Int?
    var team: String?
    var minPoints: Double?
    var sortKey: SortKey = .actual
    var ascending = false

    enum SortKey: Hashable, Identifiable {
        case actual, week
        case prediction(PredictionModel)
        case error(PredictionModel)

        var id: Self { self }

        static let allCases: [Self] = [.actual, .week]
            + PredictionModel.allCases.map(Self.prediction)
            + PredictionModel.allCases.map(Self.error)

        var label: String {
            switch self {
            case .actual: return "Actual"
            case .week: return "Week"
            case let .prediction(model): return model.shortLabel
            case let .error(model): return model.shortLabel + " Err"
            }
        }
    }

    func filteredSorted(_ players: [Player], search: String) -> [Player] {
        let filtered = players.filter { p in
            (position == nil || p.position == position?.rawValue)
                && (week == nil || p.week == week)
                && (team == nil || p.team == team)
                && (search.isEmpty || p.name.localizedCaseInsensitiveContains(search))
                && (minPoints == nil || (p.maxPrediction ?? -.greatestFiniteMagnitude) >= minPoints!)
        }
        return filtered.sorted(by: comparator)
    }

    private func comparator(_ a: Player, _ b: Player) -> Bool {
        // Push nil values to the bottom regardless of direction (matches app.js).
        switch (sortValue(a), sortValue(b)) {
        case (nil, _): return false
        case (_, nil): return true
        case let (x?, y?): return ascending ? x < y : x > y
        }
    }

    private func sortValue(_ p: Player) -> Double? {
        switch sortKey {
        case .actual: return p.actual
        case .week: return Double(p.week)
        case let .prediction(model): return p.prediction(for: model)
        case let .error(model): return Fmt.errDelta(p.prediction(for: model), p.actual)
        }
    }
}

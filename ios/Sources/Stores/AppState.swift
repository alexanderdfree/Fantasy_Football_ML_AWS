import Observation
import SwiftUI

/// Global, observable app state injected via `.environment`. Holds the two
/// cross-screen toggles (scoring format + model display) — persisted to
/// UserDefaults under the same keys the web frontend uses in localStorage.
@MainActor
@Observable
final class AppState {
    var scoring: ScoringFormat {
        didSet { UserDefaults.standard.set(scoring.rawValue, forKey: Keys.scoring) }
    }

    /// nil == "All models" (show all four), matching the web default.
    var selectedModel: PredictionModel? {
        didSet { UserDefaults.standard.set(selectedModel?.rawValue ?? "", forKey: Keys.model) }
    }

    private enum Keys {
        static let scoring = "scoringFormat"
        static let model = "modelDisplay"
    }

    init() {
        let s = UserDefaults.standard.string(forKey: Keys.scoring) ?? ""
        scoring = ScoringFormat(rawValue: s) ?? .ppr
        let m = UserDefaults.standard.string(forKey: Keys.model) ?? ""
        selectedModel = PredictionModel(rawValue: m)
    }
}

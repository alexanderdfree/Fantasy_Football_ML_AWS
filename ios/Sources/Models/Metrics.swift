import Foundation

/// `/api/metrics?scoring=` — keyed by model DISPLAY name
/// ("Ridge Regression" / "Neural Network" / "Attention NN" / "LightGBM").
typealias MetricsResponse = [String: ModelMetrics]

struct ModelMetrics: Codable, Sendable {
    let overall: MetricBlock?
    let byPosition: [PositionMetricRow]

    enum CodingKeys: String, CodingKey {
        case overall
        case byPosition = "by_position"
    }
}

/// `{mae, rmse, r2}` — `compute_metrics` output. r2 may be null (NaN-scrubbed).
struct MetricBlock: Codable, Sendable {
    let mae: Double?
    let rmse: Double?
    let r2: Double?
}

struct PositionMetricRow: Codable, Sendable {
    let position: String
    let mae: Double?
    let rmse: Double?
    let r2: Double?

    func value(_ metric: MetricKind) -> Double? {
        switch metric {
        case .mae: return mae
        case .rmse: return rmse
        case .r2: return r2
        }
    }
}

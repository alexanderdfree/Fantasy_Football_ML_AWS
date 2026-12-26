import Foundation

/// `/api/position_details?scoring=` — top-level keyed by position ("QB"…"DST").
typealias PositionDetailsResponse = [String: PositionDetail]

struct PositionDetail: Codable, Sendable {
    let label: String
    let targets: [Target]
    let specificFeatures: [String]
    let architecture: ArchSummary
    let targetMetrics: [String: TargetMetricRow]?
    let nFeatures: Int?
    let nSamplesTest: Int?

    struct Target: Codable, Sendable, Identifiable {
        let key: String
        let label: String
        var id: String { key }
    }

    struct ArchSummary: Codable, Sendable {
        let backbone: [Int]
        let headHidden: Int?

        enum CodingKeys: String, CodingKey {
            case backbone
            case headHidden = "head_hidden"
        }
    }

    /// `target_metrics[key]` — per-model errors for one raw-stat target.
    /// The "total" row carries no `unit`.
    struct TargetMetricRow: Codable, Sendable {
        let ridgeRMSE: Double?
        let nnRMSE: Double?
        let attnNNRMSE: Double?
        let lgbmRMSE: Double?
        let ridgeMAE: Double?
        let nnMAE: Double?
        let attnNNMAE: Double?
        let lgbmMAE: Double?
        let unit: String?

        func value(_ metric: MetricKind, for model: PredictionModel) -> Double? {
            switch (model, metric) {
            case (.ridge, .rmse): return ridgeRMSE
            case (.nn, .rmse): return nnRMSE
            case (.attnNN, .rmse): return attnNNRMSE
            case (.lgbm, .rmse): return lgbmRMSE
            case (.ridge, .mae): return ridgeMAE
            case (.nn, .mae): return nnMAE
            case (.attnNN, .mae): return attnNNMAE
            case (.lgbm, .mae): return lgbmMAE
            case (_, .r2): return nil
            }
        }

        enum CodingKeys: String, CodingKey {
            case ridgeRMSE = "ridge_rmse"
            case nnRMSE = "nn_rmse"
            case attnNNRMSE = "attn_nn_rmse"
            case lgbmRMSE = "lgbm_rmse"
            case ridgeMAE = "ridge_mae"
            case nnMAE = "nn_mae"
            case attnNNMAE = "attn_nn_mae"
            case lgbmMAE = "lgbm_mae"
            case unit
        }
    }

    enum CodingKeys: String, CodingKey {
        case label, targets, architecture
        case specificFeatures = "specific_features"
        case targetMetrics = "target_metrics"
        case nFeatures = "n_features"
        case nSamplesTest = "n_samples_test"
    }
}

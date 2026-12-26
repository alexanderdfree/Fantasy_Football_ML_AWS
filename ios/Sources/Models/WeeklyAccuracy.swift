import Foundation

/// `/api/weekly_accuracy?scoring=` — older responses omit the RMSE series.
struct WeeklyAccuracy: Codable, Sendable {
    let weeks: [Int]
    let ridgeRMSE: [Double?]?
    let nnRMSE: [Double?]?
    let attnNNRMSE: [Double?]?
    let lgbmRMSE: [Double?]?
    let ridgeMAE: [Double?]
    let nnMAE: [Double?]
    let attnNNMAE: [Double?]
    let lgbmMAE: [Double?]
    let scoring: String?

    func series(for model: PredictionModel, metric: MetricKind = .defaultError) -> [Double?] {
        switch (model, metric) {
        case (.ridge, .rmse): return ridgeRMSE ?? []
        case (.nn, .rmse): return nnRMSE ?? []
        case (.attnNN, .rmse): return attnNNRMSE ?? []
        case (.lgbm, .rmse): return lgbmRMSE ?? []
        case (.ridge, .mae): return ridgeMAE
        case (.nn, .mae): return nnMAE
        case (.attnNN, .mae): return attnNNMAE
        case (.lgbm, .mae): return lgbmMAE
        case (_, .r2): return []
        }
    }

    enum CodingKeys: String, CodingKey {
        case weeks
        case ridgeRMSE = "ridge_rmse"
        case nnRMSE = "nn_rmse"
        case attnNNRMSE = "attn_nn_rmse"
        case lgbmRMSE = "lgbm_rmse"
        case ridgeMAE = "ridge_mae"
        case nnMAE = "nn_mae"
        case attnNNMAE = "attn_nn_mae"
        case lgbmMAE = "lgbm_mae"
        case scoring
    }
}

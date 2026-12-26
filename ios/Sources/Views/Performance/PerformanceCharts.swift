import Charts
import SwiftUI

/// Grouped bars: one cluster per position, one bar per model.
struct PositionMetricBarChart: View {
    let metrics: MetricsResponse
    let metric: MetricKind
    let title: String
    let caption: String

    private struct Bar: Identifiable {
        let position: String
        let model: String
        let value: Double
        var id: String { "\(position)-\(model)" }
    }

    private var bars: [Bar] {
        var out: [Bar] = []
        for pos in Position.allCases {
            for model in PredictionModel.allCases {
                if let row = metrics[model.metricsDisplayName]?.byPosition.first(where: { $0.position == pos.rawValue }),
                   let value = row.value(metric) {
                    out.append(Bar(position: pos.rawValue, model: model.shortLabel, value: value))
                }
            }
        }
        return out
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.subheadline.weight(.semibold)).foregroundStyle(FFColor.textPrimary)
            Text(caption).font(.caption2).foregroundStyle(FFColor.textMuted)
            Chart(bars) { bar in
                BarMark(
                    x: .value("Position", bar.position),
                    y: .value(metric.label, bar.value)
                )
                .foregroundStyle(by: .value("Model", bar.model))
                .position(by: .value("Model", bar.model))
            }
            .chartForegroundStyleScale(ChartStyle.modelColorScale)
            .chartLegend(.hidden)
            .chartXAxis {
                AxisMarks { _ in AxisValueLabel().foregroundStyle(FFColor.textSecondary) }
            }
            .chartYAxis {
                AxisMarks { _ in
                    AxisGridLine().foregroundStyle(FFColor.border)
                    AxisValueLabel().foregroundStyle(FFColor.textSecondary)
                }
            }
            .frame(height: 200)
        }
    }
}

/// Weekly error across the test season. Break lines at missing observations.
struct WeeklyErrorLineChart: View {
    let weekly: WeeklyAccuracy
    let metric: MetricKind

    private struct P: Identifiable {
        let week: Int
        let value: Double
        let model: String
        let segment: String
        var id: String { "\(model)-\(week)" }
    }

    private var points: [P] {
        var out: [P] = []
        for model in PredictionModel.allCases {
            let series = weekly.series(for: model, metric: metric)
            var previousWeek: Int?
            var segment = ""
            for (week, error) in zip(weekly.weeks, series) {
                guard let error else { continue }
                if previousWeek != week - 1 { segment = "\(model.rawValue)-\(week)" }
                out.append(P(week: week, value: error, model: model.shortLabel, segment: segment))
                previousWeek = week
            }
        }
        return out
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Weekly \(metric.label) Across Test Season").font(.subheadline.weight(.semibold)).foregroundStyle(FFColor.textPrimary)
            let values = points
            if values.isEmpty {
                Text("Weekly \(metric.label) is unavailable for this season.")
                    .font(.caption).foregroundStyle(FFColor.textSecondary)
            } else {
                Text("Lower is better").font(.caption2).foregroundStyle(FFColor.textMuted)
                Chart(values) { p in
                    LineMark(x: .value("Week", p.week), y: .value(metric.label, p.value), series: .value("Segment", p.segment))
                        .foregroundStyle(by: .value("Model", p.model))
                        .symbol(.circle)
                        .symbolSize(12)
                }
                .chartForegroundStyleScale(ChartStyle.modelColorScale)
                .chartXAxis {
                    AxisMarks(values: .automatic(desiredCount: 6)) { _ in
                        AxisGridLine().foregroundStyle(FFColor.border)
                        AxisValueLabel().foregroundStyle(FFColor.textSecondary)
                    }
                }
                .chartYAxis {
                    AxisMarks { _ in
                        AxisGridLine().foregroundStyle(FFColor.border)
                        AxisValueLabel().foregroundStyle(FFColor.textSecondary)
                    }
                }
                .frame(height: 200)
            }
        }
    }
}

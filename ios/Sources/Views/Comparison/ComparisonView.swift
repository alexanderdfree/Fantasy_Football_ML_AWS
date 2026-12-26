import SwiftUI

/// Display attributes for source IDs supplied by the comparison response.
struct CmpSource: Identifiable {
    let key: String
    let label: String
    let color: Color
    let isModel: Bool
    var id: String { key }

    static func resolve(_ key: String, comparison: Comparison) -> CmpSource {
        if let known = cmpSources.first(where: { $0.key == key }) { return known }
        return CmpSource(key: key, label: comparison.expertsMeta?[key]?.label ?? key,
                         color: FFColor.textSecondary, isModel: false)
    }
}

private let cmpSources: [CmpSource] =
    PredictionModel.allCases.map { CmpSource(key: $0.rawValue, label: $0.shortLabel, color: $0.color, isModel: true) }
    + [
        CmpSource(key: "nflcom", label: "NFL.com", color: FFColor.textSecondary, isModel: false),
        CmpSource(key: "rotowire", label: "RotoWire", color: FFColor.textSecondary, isModel: false),
        CmpSource(key: "espn", label: "ESPN", color: FFColor.textSecondary, isModel: false),
    ]

private func valueIsBest(_ value: Double?, _ best: Double?) -> Bool {
    guard let value, let best else { return false }
    return abs(value - best) < 1e-9
}

/// Our models vs experts, preserving server scoring and cohort semantics.
struct ComparisonView: View {
    @State private var store = EndpointStore<Comparison>()
    @State private var metric: MetricKind = .defaultError

    var body: some View {
        LoadStateView(state: store.state, retry: { Task { await store.load(.comparison) } }) { comparison in
            List {
                ForEach(comparison.displayedSubsets, id: \.self) { subset in
                    Section {
                        ForEach(Position.allCases) { pos in
                            ComparisonPositionGroup(comparison: comparison, subset: subset, position: pos, metric: metric)
                        }
                    } header: {
                        Text(comparison.subsetTitle(subset))
                    } footer: {
                        if let definition = comparison.cohortDefinitions?[subset] {
                            Text(definition)
                        }
                    }
                    .listRowBackground(FFColor.bgSecondary)
                }

                Section("About this comparison") {
                    aboutNotes(comparison)
                }
                .listRowBackground(FFColor.bgSecondary)
            }
            .listStyle(.insetGrouped)
            .ffScreenBackground()
            .safeAreaInset(edge: .top) { metricBar }
        }
        .navigationTitle("Compare")
        .navigationBarTitleDisplayMode(.inline)
        .task { await store.load(.comparison) }
    }

    private var metricBar: some View {
        VStack(spacing: 4) {
            Picker("Metric", selection: $metric) {
                ForEach(MetricKind.allCases) { Text($0.label).tag($0) }
            }
            .pickerStyle(.segmented)
            .padding(.horizontal, FFSpacing.lg)
            Text(metric.hint).font(.caption2).foregroundStyle(FFColor.textMuted)
        }
        .padding(.vertical, FFSpacing.sm)
        .background(FFColor.bgPrimary)
        .overlay(alignment: .bottom) { Divider().overlay(FFColor.border) }
    }

    @ViewBuilder
    private func aboutNotes(_ comparison: Comparison) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            note("Scoring", ScoringFormat(rawValue: comparison.scoring)?.displayName ?? comparison.scoring)
            note("Actuals", comparison.actualBasisDescription)
            note("Coverage", comparison.sampleBasisDescription)
            note("Winners", "A row names a winner only when the 95% paired interval for the served model (the one the Next Week "
                + "board ranks first for that position, or the next on its chain when that model has no graded forecasts) minus "
                + "the best expert excludes zero under both MAE and RMSE; otherwise it is a statistical tie (≈). Intervals "
                + "resample whole players. The best-of-four line is context only: it gives the model family four draws. "
                + "Season-leader and expert-reference tables carry no verdict because their rows are selected on outcomes or on "
                + "a graded expert's own forecasts. A snapshot built before this rule carries no verdict.")
            if let served = comparison.servedModel, !served.isEmpty {
                note("Served model", Position.allCases.compactMap { pos in
                    served[pos.rawValue].map { "\(pos.rawValue): \(CmpSource.resolve($0, comparison: comparison).label)" }
                }.joined(separator: ", "))
            }
            if let season = comparison.evaluationSeasonNote {
                note("Evaluation season", season)
            }
            if let inputs = comparison.informationSetNote {
                note("Backtest inputs", inputs)
            }
            if comparison.isUnavailable {
                note("Availability", "Model comparison data is unavailable.")
            }
            ForEach((comparison.expertsMeta ?? [:]).keys.sorted(), id: \.self) { key in
                if let text = comparison.expertsMeta?[key]?.note {
                    note(CmpSource.resolve(key, comparison: comparison).label, text)
                }
            }
        }
        .padding(.vertical, 4)
    }

    private func note(_ title: String, _ body: String) -> some View {
        (Text(title + ". ").font(.caption2.weight(.semibold)).foregroundColor(FFColor.textPrimary)
            + Text(body).font(.caption2).foregroundColor(FFColor.textSecondary))
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// One position's accuracy rows, source coverage, and shared scoring components.
struct ComparisonPositionGroup: View {
    let comparison: Comparison
    let subset: String
    let position: Position
    let metric: MetricKind

    var body: some View {
        let sources = comparison.sourceKeys(subset: subset, position: position.rawValue)
            .map { CmpSource.resolve($0, comparison: comparison) }
        let coverage = comparison.coverage?[subset]?[position.rawValue]
        let components = coverage?.scoringComponents ?? comparison.scoringComponents?[position.rawValue]
        // Highlight only the served model's cell when the models win, or the best
        // expert's cell when the experts win; a statistical tie highlights nothing,
        // and hindsight cohorts carry no verdict at all.
        let noVerdict = Comparison.noVerdictSubsets.contains(subset)
        let winner = noVerdict ? nil : coverage?.decidedWinner
        let servedKey = noVerdict ? nil : coverage?.decidedModel
        let eligible = sources.filter { source in
            if let servedKey { return source.key == servedKey }
            return winner == "experts" ? !source.isModel : false
        }
        let eligibleKeys = Set(eligible.map(\.key))
        let values = eligible.compactMap { comparison.cell(subset: subset, position: position.rawValue, source: $0.key)?.value(metric) }
        let best = metric.best(of: values)
        let verdict = noVerdict ? nil : coverage?.verdict(metric) { key in sources.first { $0.key == key }?.label ?? key }

        DisclosureGroup {
            Text(coverage?.summary ?? "Coverage metadata unavailable")
                .font(.caption2).foregroundStyle(FFColor.textSecondary)
            if let verdict {
                Text(verdict).font(.caption2.weight(winner == nil ? .regular : .semibold))
                    .foregroundStyle(FFColor.textSecondary)
            }
            if !noVerdict, let family = coverage?.familyVerdict(metric) {
                Text(family).font(.caption2).foregroundStyle(FFColor.textMuted)
            }
            if let missing = coverage?.missingReferenceWeeks, missing > 0 {
                Text("Missing pregame reference for \(missing) evaluation weeks")
                    .font(.caption2).foregroundStyle(FFColor.textSecondary)
            }
            if let components, !components.isEmpty {
                Text("Scored components: " + components.map { $0.replacingOccurrences(of: "_", with: " ") }.joined(separator: ", "))
                    .font(.caption2).foregroundStyle(FFColor.textSecondary)
            }
            let excluded = comparison.excludedComponents?[position.rawValue] ?? [:]
            ForEach(excluded.keys.sorted(), id: \.self) { component in
                Text("Excluded " + component.replacingOccurrences(of: "_", with: " ") + ": " + (excluded[component] ?? ""))
                    .font(.caption2).foregroundStyle(FFColor.textSecondary)
            }
            ForEach(sources) { source in
                let value = comparison.cell(subset: subset, position: position.rawValue, source: source.key)?.value(metric)
                let highlighted = eligibleKeys.contains(source.key) && valueIsBest(value, best)
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Circle().fill(source.color).frame(width: 8, height: 8)
                        Text(source.label).font(.caption).foregroundStyle(FFColor.textPrimary)
                        Spacer()
                        Text(value.map { metric.format($0) } ?? "—")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(highlighted ? FFColor.accent : FFColor.textPrimary)
                            .fontWeight(highlighted ? .bold : .regular)
                    }
                    if let reason = comparison.exclusionReason(subset: subset, position: position.rawValue, source: source.key) {
                        Text("Excluded: " + reason).font(.caption2).foregroundStyle(FFColor.textMuted)
                    } else if let count = coverage?.sourceN?[source.key] {
                        Text("\(count) forecasts before shared filtering").font(.caption2).foregroundStyle(FFColor.textMuted)
                    }
                    if let bias = comparison.cell(subset: subset, position: position.rawValue, source: source.key)?.bias {
                        Text("bias " + String(format: "%+.2f", bias) + " (prediction − actual; not ranked)")
                            .font(.caption2).foregroundStyle(FFColor.textMuted)
                    }
                }
            }
        } label: {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    PositionBadge(position: position.rawValue)
                    if let coverage {
                        Text(coverage.summary).font(.caption2).foregroundStyle(FFColor.textMuted)
                    }
                }
                Spacer()
                if let best {
                    Text(metric.format(best)).font(.caption.monospacedDigit()).foregroundStyle(FFColor.accent)
                } else if verdict != nil {
                    Text("≈").font(.caption.monospacedDigit()).foregroundStyle(FFColor.textMuted)
                        .accessibilityLabel("Statistical tie")
                }
            }
        }
    }
}

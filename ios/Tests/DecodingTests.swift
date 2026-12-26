import XCTest
@testable import FFPredictor

/// Decodes models against captured and locally generated API fixtures.
/// This is the one layer testable without a UI build — it catches snake_case,
/// nullable, and keyed-dictionary mistakes in the Codable layer.
final class DecodingTests: XCTestCase {
    private struct SharedClientFixture: Decodable {
        let architecture: ModelArchitecture
        let snapshot: SnapshotResponse
        let predictions: [String: PredictionsResponse]
        let player: [String: PlayerDetail]
    }
    private func data(_ name: String) throws -> Data {
        let url = try XCTUnwrap(
            Bundle(for: Self.self).url(forResource: name, withExtension: "json"),
            "missing fixture \(name).json"
        )
        return try Data(contentsOf: url)
    }

    private func decode<T: Decodable>(_ type: T.Type, _ name: String) throws -> T {
        try JSONDecoder().decode(T.self, from: data(name))
    }

    func testRosterMembershipIsIndependentOfProjections() throws {
        let directory = try decode(RosterDirectory.self, "rosters")
        XCTAssertTrue(directory.stale)
        XCTAssertFalse(directory.refreshFailed)
        XCTAssertEqual(directory.teams, ["BUF", "LA"])
        XCTAssertEqual(directory.unmapped, 1)
        let linebacker = try XCTUnwrap(directory.matching(search: " lee ", team: "LA", position: "LB").first)
        XCTAssertEqual(linebacker.id, "LA-223")
        XCTAssertNil(linebacker.inactive)
        XCTAssertEqual(linebacker.details, "Practice Squad")
        XCTAssertEqual(directory.matching(search: "buf", team: "", position: "").first?.inactive, true)
        XCTAssertTrue(directory.matching(search: "West", team: "LA", position: "").isEmpty)
    }

    func testPredictions() throws {
        let response = try decode(PredictionsResponse.self, "predictions_qb_w1")
        XCTAssertFalse(response.players.isEmpty)
        XCTAssertEqual(response.scoring, "ppr")
        XCTAssertNotNil(response.players.first?.ridgePred)
        XCTAssertNotNil(response.players.first?.attnNNPred)
    }

    func testSnapshot() throws {
        let snapshot = try decode(SnapshotResponse.self, "snapshot")
        XCTAssertFalse(snapshot.players(.ppr).isEmpty)
        XCTAssertFalse(snapshot.players(.halfPPR).isEmpty)
        XCTAssertFalse(snapshot.weeks.isEmpty)
    }

    func testSharedServerFixturesPreserveScoringAndMissingValues() throws {
        let fixture = try decode(SharedClientFixture.self, "client_contract")
        XCTAssertEqual(fixture.architecture.positions["QB"]?.backboneLayers, [7])
        XCTAssertEqual(fixture.architecture.positions["QB"]?.metadataSource, "bundle")
        XCTAssertEqual(fixture.architecture.positions["TE"]?.metadataSource, "config_fallback")
        for scoring in ScoringFormat.allCases {
            let players = fixture.snapshot.players(scoring)
            XCTAssertEqual(fixture.player[scoring.rawValue]?.season, 2025)
            XCTAssertEqual(Set(players.map(\.position)), Set(Position.allCases.map(\.rawValue)))
            XCTAssertEqual(fixture.predictions[scoring.rawValue]?.players.count, 6)
            XCTAssertEqual(players.first(where: { $0.position == "K" })?.ridgePred, 0)
            XCTAssertNil(players.first(where: { $0.position == "TE" })?.ridgePred)
            XCTAssertEqual(fixture.player[scoring.rawValue]?.weekly.first?.actual,
                           players.first(where: { $0.position == "QB" })?.actual)
        }
        XCTAssertEqual(fixture.snapshot.players(.ppr).first?.actual, 30)
        XCTAssertEqual(fixture.snapshot.players(.standard).first?.actual, 10)
        XCTAssertEqual(fixture.snapshot.degradedPositions, ["TE"])
    }

    func testPlayerDetail() throws {
        let detail = try decode(PlayerDetail.self, "player")
        XCTAssertFalse(detail.weekly.isEmpty)
        XCTAssertNotNil(detail.seasonAvg)
        XCTAssertNotNil(detail.weekly.first?.attnNNPred)
    }

    func testBreakdown() throws {
        let breakdown = try decode(Breakdown.self, "breakdown")
        XCTAssertFalse(breakdown.components.isEmpty)
        XCTAssertNotNil(breakdown.components.first?.value(for: .attnNN))
    }

    func testMetrics() throws {
        XCTAssertEqual(MetricKind.defaultError, .rmse)
        XCTAssertEqual(MetricKind.errors, [.rmse, .mae])
        XCTAssertEqual(MetricKind.allCases, [.rmse, .mae, .r2])
        let metrics = try decode(MetricsResponse.self, "metrics")
        XCTAssertNotNil(metrics[PredictionModel.ridge.metricsDisplayName]?.overall?.rmse)
        XCTAssertNotNil(metrics[PredictionModel.ridge.metricsDisplayName]?.overall?.mae)
        XCTAssertEqual(metrics[PredictionModel.attnNN.metricsDisplayName]?.byPosition.isEmpty, false)
    }

    func testWeeklyAccuracy() throws {
        let weekly = try decode(WeeklyAccuracy.self, "weekly_accuracy")
        XCTAssertEqual(weekly.weeks.count, weekly.ridgeMAE.count)
        XCTAssertEqual(weekly.series(for: .lgbm, metric: .mae).count, weekly.weeks.count)
    }

    func testWeeklyAccuracyUsesPublishedRMSEAndPreservesMissingWeeks() throws {
        let payload = """
        {"weeks":[1,2], "ridge_rmse":[0,null], "nn_rmse":[3,4], "attn_nn_rmse":[5,6], "lgbm_rmse":[7,8],
         "ridge_mae":[0,1], "nn_mae":[1,2], "attn_nn_mae":[3,4], "lgbm_mae":[5,6]}
        """
        let weekly = try JSONDecoder().decode(WeeklyAccuracy.self, from: Data(payload.utf8))
        XCTAssertEqual(weekly.series(for: .ridge), [0, nil])
        XCTAssertEqual(weekly.series(for: .nn), [3, 4])
        XCTAssertEqual(weekly.series(for: .attnNN), [5, 6])
        XCTAssertEqual(weekly.series(for: .lgbm), [7, 8])
        XCTAssertEqual(weekly.series(for: .ridge, metric: .mae), [0, 1])

        let legacy = #"{"weeks":[1],"ridge_mae":[1],"nn_mae":[1],"attn_nn_mae":[1],"lgbm_mae":[1]}"#
        let old = try JSONDecoder().decode(WeeklyAccuracy.self, from: Data(legacy.utf8))
        XCTAssertTrue(old.series(for: .nn).isEmpty)
        XCTAssertEqual(old.series(for: .nn, metric: .mae), [1])
    }

    func testPositionErrorsKeepRMSEAndMAESeparate() throws {
        let payload = """
        {"passing_tds":{"ridge_rmse":0, "nn_rmse":null, "attn_nn_rmse":0.5, "lgbm_rmse":1, "nn_mae":0.4},
         "total":{"ridge_mae":1, "ridge_rmse":2, "nn_rmse":3, "lgbm_mae":4}}
        """
        let rows = try JSONDecoder().decode([String: PositionDetail.TargetMetricRow].self, from: Data(payload.utf8))
        let target = try XCTUnwrap(rows["passing_tds"])
        XCTAssertEqual(target.value(.defaultError, for: .ridge), 0)
        XCTAssertNil(target.value(.defaultError, for: .nn))
        XCTAssertEqual(target.value(.mae, for: .nn), 0.4)
        XCTAssertEqual(target.value(.defaultError, for: .attnNN), 0.5)
        XCTAssertEqual(target.value(.defaultError, for: .lgbm), 1)
        XCTAssertEqual(rows["total"]?.value(.defaultError, for: .ridge), 2)
        XCTAssertEqual(rows["total"]?.value(.defaultError, for: .nn), 3)
        XCTAssertNil(rows["total"]?.value(.defaultError, for: .lgbm))
        XCTAssertEqual(rows["total"]?.value(.mae, for: .lgbm), 4)
    }

    func testPositionDetails() throws {
        let details = try decode(PositionDetailsResponse.self, "position_details")
        XCTAssertNotNil(details["QB"])
        XCTAssertFalse(details["QB"]?.targets.isEmpty ?? true)
        XCTAssertNotNil(details["QB"]?.targetMetrics?["total"])
        XCTAssertNotNil(details["QB"]?.targetMetrics?["passing_yards"]?.unit)
    }

    func testModelArchitecture() throws {
        let arch = try decode(ModelArchitecture.self, "model_architecture")
        XCTAssertNotNil(arch.positions["QB"])
        XCTAssertFalse(arch.overview.ensemble.isEmpty)
        XCTAssertFalse(arch.positions["QB"]?.features.isEmpty ?? true)
    }

    func testMissingComparisonMetadataDoesNotImplyCurrentBasis() throws {
        let data = Data(#"{"scoring":"ppr","model_source":"cached","subsets":{"all":{}}}"#.utf8)
        let comparison = try JSONDecoder().decode(Comparison.self, from: data)
        XCTAssertNil(comparison.sampleBasis)
        XCTAssertNil(comparison.coverage)
        XCTAssertTrue(comparison.sampleBasisDescription.contains("does not specify"))
        XCTAssertTrue(comparison.actualBasisDescription.contains("does not specify"))
        XCTAssertFalse(comparison.displayedSubsets.contains("weekly_reference_top24"))
    }

    func testCurrentComparisonContractAcrossAllPositions() throws {
        let comparison = try decode(Comparison.self, "comparison_current")
        XCTAssertEqual(comparison.sampleBasis, "shared_player_weeks")
        XCTAssertEqual(comparison.actualBasis, "shared_projected_components_v2")
        XCTAssertNotNil(comparison.excludedComponents?["DST"]?["points_allowed"])
        XCTAssertEqual(
            comparison.displayedSubsets,
            ["weekly_depth_starters", "all", "elite_top24", "weekly_reference_top24", "top30", "top12"]
        )
        XCTAssertEqual(comparison.subsetTitle("weekly_depth_starters"), "Expected starters · pregame depth chart")
        XCTAssertEqual(comparison.subsetTitle("elite_top24"), "Prior-season elite · top 24")
        for position in Position.allCases {
            XCTAssertFalse(comparison.scoringComponents?[position.rawValue]?.isEmpty ?? true)
            for subset in comparison.displayedSubsets {
                let coverage = try XCTUnwrap(comparison.coverage?[subset]?[position.rawValue])
                let sources = comparison.sourceKeys(subset: subset, position: position.rawValue)
                XCTAssertTrue(sources.contains("espn"))
                for source in sources {
                    if let cell = comparison.cell(subset: subset, position: position.rawValue, source: source) {
                        XCTAssertEqual(cell.n, coverage.n, "Every source must use the shared sample")
                    }
                }
            }
        }
        XCTAssertEqual(
            comparison.cohortDefinitions?["weekly_reference_top24"],
            "Top 24 per week by the archived shared-component RotoWire forecast (ESPN for K). Selected by a graded "
                + "expert's own forecasts, which penalizes that expert (winner's curse); a secondary view, not the headline"
        )
        XCTAssertNotNil(comparison.cohortDefinitions?["weekly_depth_starters"])
        XCTAssertNotNil(comparison.evaluationSeasonNote)
        // NFL.com offense is displayed but never graded.
        XCTAssertNil(comparison.cell(subset: "all", position: "QB", source: "nflcom"))
        XCTAssertNotNil(comparison.exclusionReason(subset: "all", position: "QB", source: "nflcom"))
        // The fixture's exact ridge forecasts beat both experts under MAE and RMSE.
        let qb = try XCTUnwrap(comparison.coverage?["all"]?["QB"])
        XCTAssertEqual(qb.decidedWinner, "models")
        XCTAssertEqual(comparison.cell(subset: "all", position: "QB", source: "ridge")?.bias, 0)
        XCTAssertTrue(qb.verdict(.mae)?.hasPrefix("Models ahead") ?? false)
        XCTAssertTrue(qb.verdict(.defaultError)?.hasSuffix("RMSE") ?? false)
        XCTAssertTrue(qb.verdict(.r2)?.hasSuffix("RMSE") ?? false)
        // The verdict grades the served model (ADR-0003 head selection), and only
        // that model's cell is highlighted; best of four is context beneath it.
        XCTAssertEqual(comparison.servedModel?["QB"], "attn_nn")
        XCTAssertEqual(comparison.servedModel?["K"], "ridge")
        XCTAssertEqual(qb.decidedModel, "attn_nn")
        XCTAssertTrue(qb.verdict(.mae) { _ in "Attention NN" }?.contains("Attention NN − best expert") ?? false)
        XCTAssertTrue(qb.familyVerdict(.mae)?.hasPrefix("best of four − best expert") ?? false)
        XCTAssertNotNil(comparison.informationSetNote)
        // Hindsight cohorts carry cells but no interval and no verdict.
        let top12 = try XCTUnwrap(comparison.coverage?["top12"]?["QB"])
        XCTAssertEqual(top12.uncertainty?.status, "not_applicable")
        XCTAssertNil(top12.decidedWinner)
        XCTAssertNil(top12.verdict(.mae))
        XCTAssertNotNil(comparison.cell(subset: "top12", position: "QB", source: "ridge"))
        // WR: the exact Ridge wins best of four, but the served LightGBM loses to
        // both experts, so the row is decided for the experts.
        let wr = try XCTUnwrap(comparison.coverage?["all"]?["WR"])
        XCTAssertEqual(wr.uncertainty?.winner, "models")
        XCTAssertEqual(wr.decidedWinner, "experts")
        XCTAssertNil(wr.decidedModel)
        XCTAssertTrue(wr.verdict(.mae) { _ in "LightGBM" }?.hasPrefix("Experts ahead · LightGBM − best expert +4.00") ?? false)
        XCTAssertTrue(wr.familyVerdict(.mae)?.hasSuffix("· models ahead") ?? false)
        // The iOS board ranks by the same chain the served verdict grades.
        for (position, key) in comparison.servedModel ?? [:] {
            XCTAssertEqual(ServedModelChain.chain(for: position).first?.rawValue, key, position)
        }
        XCTAssertEqual(ServedModelChain.chain(for: "K").first, .ridge)
        XCTAssertEqual(comparison.subsetTitle("top12"), "Season leaders · top 12")
        XCTAssertEqual(CmpSource.resolve("espn", comparison: comparison).label, "ESPN")
    }

    func testCurrentComparisonMissingCoverageAndZeroAreDistinct() throws {
        let comparison = try decode(Comparison.self, "comparison_current")
        XCTAssertEqual(comparison.cell(subset: "all", position: "K", source: "espn")?.mae, 0)
        XCTAssertNil(comparison.cell(subset: "all", position: "K", source: "nflcom"))
        XCTAssertNotNil(comparison.exclusionReason(subset: "all", position: "K", source: "nflcom"))
        let rb = try XCTUnwrap(comparison.coverage?["all"]?["RB"])
        XCTAssertEqual(rb.n, 5)
        XCTAssertEqual(rb.cohortN, 6)
        XCTAssertEqual(rb.sourceN?["espn"], 5)
        XCTAssertEqual(rb.sourceN?["ridge"], 6)
        let wr = try XCTUnwrap(comparison.coverage?["weekly_reference_top24"]?["WR"])
        XCTAssertEqual(wr.status, "partial")
        XCTAssertEqual(wr.missingReferenceWeeks, 1)
        XCTAssertTrue(wr.summary.contains("partial reference"))
        let dst = try XCTUnwrap(comparison.coverage?["weekly_reference_top24"]?["DST"])
        XCTAssertEqual(dst.status, "unavailable")
        XCTAssertEqual(dst.reason, "no_reference_for_evaluation_seasons")
        XCTAssertTrue(dst.summary.hasPrefix("Unavailable"))
        XCTAssertEqual(comparison.coverage?["all"]?["TE"]?.reason, "shared_actual_components_missing")
    }

    func testComparisonDoesNotInferNewSourceOrBasisMeaning() throws {
        var payload = try XCTUnwrap(JSONSerialization.jsonObject(with: data("comparison_current")) as? [String: Any])
        payload["sample_basis"] = "future_sample_basis"
        payload["actual_basis"] = "future_actual_basis"
        payload["subsets"] = ["all": ["QB": ["future_source": ["mae": 0.0, "n": 3]]]]
        payload.removeValue(forKey: "coverage")
        payload.removeValue(forKey: "excluded_sources")
        let comparison = try JSONDecoder().decode(Comparison.self, from: JSONSerialization.data(withJSONObject: payload))
        XCTAssertEqual(comparison.sourceKeys(subset: "all", position: "QB"), ["future_source"])
        XCTAssertTrue(comparison.sampleBasisDescription.contains("future_sample_basis"))
        XCTAssertTrue(comparison.actualBasisDescription.contains("future_actual_basis"))
        XCTAssertFalse(comparison.sampleBasisDescription.contains("same regular-season"))
        XCTAssertEqual(CmpSource.resolve("future_source", comparison: comparison).label, "future_source")
    }

    func testBenchmarkHistory() throws {
        let history = try decode(BenchmarkHistory.self, "benchmark_history")
        XCTAssertFalse(history.rows.isEmpty)
        XCTAssertFalse(history.targetLabels.isEmpty)
        XCTAssertFalse(history.targetUnits.isEmpty)
    }

    func testWikiIndex() throws {
        let entries = try decode([WikiIndexEntry].self, "wiki_index")
        XCTAssertFalse(entries.isEmpty)
        XCTAssertFalse(entries.first?.group.isEmpty ?? true)
    }

    func testUpcomingWarming() throws {
        // Offseason / not-yet-built returns the warming sentinel.
        let upcoming = try decode(UpcomingWeek.self, "upcoming_week")
        XCTAssertEqual(upcoming.status, "warming")
    }

    func testLiveWarningsIncludeInputAgeAndInactiveCoverageAndFiltersFollowRows() throws {
        let json = """
        {"available":true, "generated_at":"2026-12-26T18:00:00Z",
         "freshness":{"status":"fresh","age_seconds":14390,"max_age_seconds":14400},
         "data_quality":{"status":"degraded","issues":[{"source":"inactives","message":"Missing lists for NE."}]},
         "gameday":{"started_teams":["IND","CIN"],"all_started":false},
         "scoring":{"ppr":[{"player_id":"1","name":"Kicker","team":"NE","position":"K","ridge_pred":0},
                           {"player_id":"NE","name":"Defense","team":"NE","position":"DST"}]}}
        """
        let week = try JSONDecoder().decode(UpcomingWeek.self, from: Data(json.utf8))
        let received = Date()
        XCTAssertEqual(week.warnings(receivedAt: received, now: received), ["Missing lists for NE."])
        XCTAssertTrue(week.warnings(receivedAt: received, now: received.addingTimeInterval(11))
            .contains { $0.contains("out of date") })
        XCTAssertEqual(week.slate(.ppr, now: received).disabledPositions, Set([.qb, .rb, .wr, .te]))
        XCTAssertEqual(week.gameday?.startedTeams, ["IND", "CIN"])
    }

    func testKickerNoteUsesChartTimeWhenRefreshFails() throws {
        let json = """
        {"available":true,"freshness":{"status":"fresh","age_seconds":0},
         "data_quality":{"status":"complete","notes":[
           {"source":"contracts","message":"Verified first-year signings."},
           {"source":"kicker_role","team":"KC","message":"KC lists Tucker first.",
            "retrieved_at":"2026-12-26T12:00:00.000000+00:00"}]}}
        """
        let received = try XCTUnwrap(Fmt.isoDate("2026-12-26T16:00:00Z"))
        let week = try JSONDecoder().decode(UpcomingWeek.self, from: Data(json.utf8))
        XCTAssertEqual(week.warnings(receivedAt: received, now: received), ["KC lists Tucker first."])
        let uncertain = ["Multiple kickers are eligible for KC. The starting role is uncertain."]
        XCTAssertEqual(week.warnings(receivedAt: received, now: received.addingTimeInterval(1)), uncertain)
        for timestamp in ["2026-12-26T16:05:01Z", "2026-12-26T16:00:00", "invalid"] {
            let changed = json.replacingOccurrences(of: "2026-12-26T12:00:00.000000+00:00", with: timestamp)
            let invalid = try JSONDecoder().decode(UpcomingWeek.self, from: Data(changed.utf8))
            XCTAssertEqual(invalid.warnings(receivedAt: received, now: received), uncertain)
        }
    }

    func testKickerExpirySchedulesATickBetweenMinuteUpdates() throws {
        let json = """
        {"available":true,"freshness":{"status":"fresh","age_seconds":0},
         "data_quality":{"status":"complete","notes":[
          {"source":"kicker_role","team":"KC","message":"KC first.","retrieved_at":"2026-12-26T12:00:42Z"},
          {"source":"kicker_role","team":"LV","message":"LV first.","retrieved_at":"2026-12-26T12:00:16Z"},
          {"source":"contracts","retrieved_at":"2026-12-26T12:00:25Z"}]}}
        """
        let week = try JSONDecoder().decode(UpcomingWeek.self, from: Data(json.utf8))
        let start = try XCTUnwrap(Fmt.isoDate("2026-12-26T16:00:00Z"))
        let timeline = UpcomingSchedule(kickerExpirations: week.kickerExpirations)
        let ticks = Array(timeline.entries(from: start, mode: .normal).prefix(4))
        XCTAssertEqual(ticks, [start, start.addingTimeInterval(16.001), start.addingTimeInterval(42.001),
                               start.addingTimeInterval(60)])
        let warnings = week.warnings(receivedAt: start, now: ticks[1])
        XCTAssertTrue(warnings.contains("KC first."))
        XCTAssertFalse(warnings.contains("LV first."))
        XCTAssertFalse(week.warnings(receivedAt: start, now: ticks[2]).contains("KC first."))
    }

    func testUpcomingWarningsExpireByTeamAtKickoff() throws {
        let json = """
        {"available":true,"freshness":{"status":"fresh","age_seconds":0},
         "games":[{"home_team":"DAL","away_team":"JAX","kickoff":"2026-12-26T17:00Z"},
                  {"home_team":"KC","away_team":"LV","kickoff":"2026-12-26T18:00Z"}],
         "data_quality":{"status":"degraded",
           "issues":[{"source":"weather","kind":"pending","team":"DAL","message":"DAL roof pending."}],
           "notes":[{"source":"kicker_role","team":"KC","message":"KC lists Tucker first.",
                     "retrieved_at":"2026-12-26T16:00:00Z"}]}}
        """
        let week = try JSONDecoder().decode(UpcomingWeek.self, from: Data(json.utf8))
        let received = try XCTUnwrap(Fmt.isoDate("2026-12-26T16:00:00Z"))
        func warnings(after seconds: TimeInterval) -> [String] {
            let now = received.addingTimeInterval(seconds)
            return week.warnings(receivedAt: received, now: now, startedTeams: week.slate(.ppr, now: now).startedTeams)
        }
        XCTAssertEqual(warnings(after: 0), ["DAL roof pending.", "KC lists Tucker first."])
        XCTAssertEqual(warnings(after: 3600), ["KC lists Tucker first."])
        XCTAssertEqual(warnings(after: 7200), [])
    }

    func testUpcomingSlateAdvancesAtKickoffWithoutAnotherResponse() throws {
        let json = """
        {"available":true, "gameday":{"started_teams":["IND","CIN"],"all_started":false},
         "source_status":{"missing_kicker_teams":["BUF","KC"]},
         "freshness":{"status":"fresh","age_seconds":60},"data_quality":{"status":"complete"},
         "games":[{"home_team":"NE","away_team":"BUF","kickoff":"2026-12-26T21:30Z"},
                  {"home_team":"KC","away_team":"LV","kickoff":"2026-12-26T17:30:00-05:00"}],
         "scoring":{"ppr":[{"player_id":"1","name":"Kicker","team":"NE","position":"K"},
                           {"player_id":"BUF","name":"Defense","team":"BUF","position":"DST"},
                           {"player_id":"2","name":"Receiver","team":"KC","position":"WR"}],
                    "standard":[{"player_id":"1","name":"Kicker","team":"NE","position":"K"}]}}
        """
        let week = try JSONDecoder().decode(UpcomingWeek.self, from: Data(json.utf8))
        let kickoff = try XCTUnwrap(Fmt.isoDate("2026-12-26T21:30:00Z"))
        let before = week.slate(.ppr, now: kickoff.addingTimeInterval(-1))
        XCTAssertEqual(before.players.count, 3)
        XCTAssertFalse(before.disabledPositions.contains(.k))
        let atKickoff = week.slate(.ppr, now: kickoff)
        XCTAssertEqual(atKickoff.players.map(\.team), ["KC"])
        XCTAssertEqual(atKickoff.startedTeams, Set(["IND", "CIN", "NE", "BUF"]))
        XCTAssertEqual(week.warnings(receivedAt: kickoff, now: kickoff, startedTeams: atKickoff.startedTeams),
                       ["No active kicker available for KC."])
        XCTAssertTrue(atKickoff.disabledPositions.isSuperset(of: [.k, .dst]))
        XCTAssertFalse(atKickoff.allStarted)
        XCTAssertTrue(week.slate(.standard, now: kickoff).players.isEmpty)
        let final = week.slate(.ppr, now: kickoff.addingTimeInterval(3600))
        XCTAssertTrue(final.players.isEmpty)
        XCTAssertTrue(final.allStarted)
        XCTAssertEqual(final.disabledPositions, Set(Position.allCases))
    }

    func testUnknownKickoffsStayVisibleAndServerFlagsStillApply() throws {
        let json = """
        {"available":true, "gameday":{"started_teams":["IND"],"all_started":false},
         "games":[{"home_team":"NE","away_team":"BUF","kickoff":"2026-12-26T21:30:00"},
                  {"home_team":"KC","away_team":"LV","kickoff":"unknown"},
                  {"home_team":"DAL","away_team":"PHI","kickoff":"2026-12-26T21:30Z"},
                  {"home_team":"DAL","away_team":"NYG","kickoff":"2026-12-27T21:30Z"}],
         "scoring":{"ppr":[{"player_id":"1","name":"Kicker","team":"NE","position":"K"},
                           {"player_id":"2","name":"Receiver","team":"KC","position":"WR"},
                           {"player_id":"DAL","name":"Defense","team":"DAL","position":"DST"},
                           {"player_id":"IND","name":"Defense","team":"IND","position":"DST"}]}}
        """
        let week = try JSONDecoder().decode(UpcomingWeek.self, from: Data(json.utf8))
        let now = try XCTUnwrap(Fmt.isoDate("2026-12-27T00:00:00Z"))
        let slate = week.slate(.ppr, now: now)
        XCTAssertEqual(slate.players.map(\.team), ["NE", "KC", "DAL"])
        XCTAssertFalse(slate.allStarted)

        let finished = #"{"available":true,"gameday":{"all_started":true},"scoring":{"ppr":[]}}"#
        let empty = try JSONDecoder().decode(UpcomingWeek.self, from: Data(finished.utf8))
        XCTAssertTrue(empty.slate(.ppr, now: now).allStarted)
    }

    func testRepeatedBenchmarkCommitKeepsDistinctRunIdentity() throws {
        let rows = """
        [{"timestamp":"2026-09-10T01:00:00","git_hash":"abc1234","pr_number":1,
          "training_skipped":false,"positions":[],"ridge":[],"nn":[],"attn_nn":[],"lgbm":[]},
         {"timestamp":"2026-09-10T02:00:00","git_hash":"abc1234","pr_number":1,
          "training_skipped":false,"positions":[],"ridge":[],"nn":[],"attn_nn":[],"lgbm":[]}]
        """
        let decoded = try JSONDecoder().decode([BenchmarkHistory.Row].self, from: Data(rows.utf8))
        XCTAssertNotEqual(decoded[0].id, decoded[1].id)
    }

    func testHistoryDetailsUseSelectedMetricAcrossModels() throws {
        let payload = """
        {"training_skipped":false,"positions":["QB"],
         "ridge":[{"position":"QB","per_target":{"interceptions":1}}],
         "nn":[{"position":"QB","per_target_rmse":{"passing_yards":25}}],
         "attn_nn":[{"position":"QB","per_target_rmse":{"passing_tds":0}}],"lgbm":[]}
        """
        let row = try JSONDecoder().decode(BenchmarkHistory.Row.self, from: Data(payload.utf8))
        XCTAssertEqual(row.targetKeys(for: .qb, metric: .defaultError), ["passing_tds", "passing_yards"])
        XCTAssertEqual(row.targetKeys(for: .qb, metric: .mae), ["interceptions"])
        XCTAssertTrue(row.targetKeys(for: .te, metric: .defaultError).isEmpty)
    }

    func testSameTimestampBenchmarkRunsUseCanonicalIdentityAndIndependentDeltas() throws {
        let values = [1.5, 2.0, 1.0] // newest first: improvement, regression, baseline
        let entries: [[String: Any]] = values.enumerated().map { index, value in
            ["run_id": "2026-09-10T13:43:22_5044ea66_seed\(index)",
             "timestamp": "2026-09-10T13:43:22", "git_hash": "5044ea66",
             "training_skipped": false, "positions": ["QB"],
             "ridge": [["position": "QB", "mae": value]],
             "nn": [], "attn_nn": [], "lgbm": []]
        }
        let data = try JSONSerialization.data(withJSONObject: entries)
        let rows = try JSONDecoder().decode([BenchmarkHistory.Row].self, from: data)
        XCTAssertEqual(Set(rows.map(\.id)).count, 3)
        XCTAssertEqual(rows.map(\.id), entries.map { $0["run_id"] as! String })
        let deltas = HistoryDeltas(rows: rows, metric: .mae)
        switch deltas.tint(rowID: rows[0].id, position: "QB", model: .ridge) {
        case .improve?: break
        default: XCTFail("The newest run improved independently")
        }
        switch deltas.tint(rowID: rows[1].id, position: "QB", model: .ridge) {
        case .regress?: break
        default: XCTFail("The middle run regressed independently")
        }
        XCTAssertNil(deltas.tint(rowID: rows[2].id, position: "QB", model: .ridge))
    }

    func testAbsentOrEmptyBenchmarkRunIDPreservesLegacyIdentity() throws {
        let base: [String: Any] = ["timestamp": "2026-09-10T01:00:00", "git_hash": "abc1234",
                                  "pr_number": 1, "training_skipped": false,
                                  "positions": [], "ridge": [], "nn": [], "attn_nn": [], "lgbm": []]
        for runID in [nil, "", "   "] as [String?] {
            var entry = base
            if let runID { entry["run_id"] = runID }
            let data = try JSONSerialization.data(withJSONObject: entry)
            let row = try JSONDecoder().decode(BenchmarkHistory.Row.self, from: data)
            XCTAssertEqual(row.id, "abc1234|2026-09-10T01:00:00|1")
        }
    }

    func testVegasSpreadUsesTheAPITeamMarginConvention() {
        // A +3.5 API margin implies (47.5 + 3.5) / 2 = 25.5 points for
        // this team versus 22 for its opponent: it is the favorite at -3.5.
        XCTAssertEqual(Fmt.vegasSpread(3.5).label, "Fav")
        XCTAssertEqual(Fmt.vegasSpread(3.5).value, "-3.5")
        XCTAssertEqual(Fmt.vegasSpread(-3.5).label, "Dog")
        XCTAssertEqual(Fmt.vegasSpread(-3.5).value, "+3.5")
    }
}

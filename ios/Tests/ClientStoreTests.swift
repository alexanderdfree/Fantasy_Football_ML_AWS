import XCTest
@testable import FFPredictor

private actor ScriptedAPI: APIProviding {
    var results: [Result<Data, APIError>]
    var paths: [String] = []
    init(_ results: [Result<Data, APIError>]) { self.results = results }
    func rawData(_ endpoint: Endpoint) async throws -> Data {
        paths.append(endpoint.path)
        guard !results.isEmpty else { throw APIError.transport("Unexpected request") }
        return try results.removeFirst().get()
    }
}

private actor ControlledAPI: APIProviding {
    var requests: [Endpoint] = []
    var pending: [CheckedContinuation<Data, Error>] = []
    func rawData(_ endpoint: Endpoint) async throws -> Data {
        requests.append(endpoint)
        return try await withCheckedThrowingContinuation { pending.append($0) }
    }
    func waitForRequests(_ count: Int) async {
        while requests.count < count { await Task.yield() }
    }
    func complete(_ index: Int, _ result: Result<Data, APIError>) {
        switch result {
        case .success(let data): pending[index].resume(returning: data)
        case .failure(let error): pending[index].resume(throwing: error)
        }
    }
    func scoring(_ index: Int) -> String? {
        requests[index].query.first { $0.name == "scoring" }?.value
    }
}

private final class MemorySnapshotCache: SnapshotCaching {
    var data: Data?
    init(_ data: Data? = nil) { self.data = data }
    func load() -> SnapshotResponse? { data.flatMap { try? JSONDecoder().decode(SnapshotResponse.self, from: $0) } }
    func save(_ data: Data) { self.data = data }
}

@MainActor
final class ClientStoreTests: XCTestCase {
    private func fixture(_ name: String) throws -> Data {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: name, withExtension: "json"))
        return try Data(contentsOf: url)
    }

    func testComparisonRetryAfterFailureAndReuseAfterSuccess() async throws {
        let api = ScriptedAPI([.failure(.http(500)), .success(try fixture("comparison_current"))])
        let store = EndpointStore<Comparison>(api: api)
        await store.load(.comparison)
        guard case .failed = store.state else { return XCTFail("Expected a failure") }
        await store.load(.comparison)
        XCTAssertEqual(store.state.value?.sampleBasis, "shared_player_weeks")
        await store.load(.comparison)
        let paths = await api.paths
        XCTAssertEqual(paths, ["api/comparison", "api/comparison"])
    }

    func testEndpointRetryWinsOverOlderSuccessOrFailure() async {
        let older = Data(#"[{"slug":"doc","name":"old","group":"Audit"}]"#.utf8)
        let newer = Data(#"[{"slug":"doc","name":"new","group":"Audit"}]"#.utf8)
        for result in [Result<Data, APIError>.success(older), .failure(.http(500))] {
            let api = ControlledAPI()
            let store = EndpointStore<[WikiIndexEntry]>(api: api)
            let earlier = Task { await store.load(.wikiIndex) }
            await api.waitForRequests(1)
            let retry = Task { await store.load(.wikiIndex) }
            await api.waitForRequests(2)
            await api.complete(1, .success(newer))
            await retry.value
            await api.complete(0, result)
            await earlier.value
            XCTAssertEqual(store.state.value?.first?.name, "new")
        }
    }

    func testExplicitHistoryRefreshReplacesCachedResponse() async {
        let api = ScriptedAPI(["old", "new"].map { revision in
            .success(Data("""
            {"repo_slug":"\(revision)","rows":[],"target_labels":{},"target_units":{}}
            """.utf8))
        })
        let store = EndpointStore<BenchmarkHistory>(api: api)
        await store.load(.benchmarkHistory)
        XCTAssertEqual(store.state.value?.repoSlug, "old")
        await store.load(.benchmarkHistory, refresh: true)
        XCTAssertEqual(store.state.value?.repoSlug, "new")
    }

    func testFailedRefreshRetainsSavedSnapshotAndMarksItStale() async throws {
        let bytes = try fixture("snapshot")
        let cache = MemorySnapshotCache(bytes)
        let api = ScriptedAPI([.failure(.transport("Offline"))])
        let store = SnapshotStore(api: api, cache: cache)
        await store.hydrate(scoring: .ppr)
        XCTAssertTrue(store.hasData)
        XCTAssertTrue(store.usingSnapshot)
        XCTAssertTrue(store.isStale)
        XCTAssertFalse(store.players(.standard).isEmpty)
        XCTAssertEqual(cache.data, bytes)
        XCTAssertEqual(store.errorMessage, "Offline")
    }

    func testSnapshot404ReplacesSavedRowsWithLiveRows() async throws {
        let cache = MemorySnapshotCache(try fixture("snapshot"))
        let live = try fixture("predictions_qb_w1")
        let api = ScriptedAPI([.failure(.http(404)), .success(live)])
        let store = SnapshotStore(api: api, cache: cache)
        await store.hydrate(scoring: .ppr)
        let expected = try JSONDecoder().decode(PredictionsResponse.self, from: live)
        XCTAssertEqual(store.players(.ppr), expected.players)
        XCTAssertEqual(store.weeks, Set(expected.players.map(\.week)).sorted())
        XCTAssertEqual(store.teams, Set(expected.players.map(\.team).filter { !$0.isEmpty }).sorted())
        XCTAssertFalse(store.usingSnapshot)
        XCTAssertFalse(store.isStale)
        XCTAssertNil(store.errorMessage)
        let paths = await api.paths
        XCTAssertEqual(paths, ["api/snapshot", "api/predictions"])
    }

    func testFailedLiveFallbackKeepsSavedRows() async throws {
        let cache = MemorySnapshotCache(try fixture("snapshot"))
        let api = ScriptedAPI([.failure(.http(404)), .failure(.http(503))])
        let store = SnapshotStore(api: api, cache: cache)
        await store.hydrate(scoring: .ppr)
        XCTAssertTrue(store.usingSnapshot)
        XCTAssertTrue(store.isStale)
        XCTAssertFalse(store.players(.ppr).isEmpty)
    }

    func testSuccessfulRefreshClearsStaleStateAndPersistsBytes() async throws {
        let bytes = try fixture("snapshot")
        let cache = MemorySnapshotCache()
        let api = ScriptedAPI([.failure(.http(500)), .success(bytes)])
        let store = SnapshotStore(api: api, cache: cache)
        await store.hydrate(scoring: .ppr)
        XCTAssertNotNil(store.errorMessage)
        await store.hydrate(scoring: .ppr)
        XCTAssertFalse(store.isStale)
        XCTAssertNil(store.errorMessage)
        XCTAssertEqual(cache.data, bytes)
    }

    func testOlderSnapshotCannotReplaceNewerResponseOrMarkItStale() async throws {
        let old = try fixture("snapshot")
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: old) as? [String: Any])
        object["weeks"] = [99]
        let latest = try JSONSerialization.data(withJSONObject: object)
        for result in [Result<Data, APIError>.success(old), .failure(.http(500))] {
            let api = ControlledAPI()
            let cache = MemorySnapshotCache()
            let store = SnapshotStore(api: api, cache: cache)
            let first = Task { await store.hydrate(scoring: .ppr) }
            await api.waitForRequests(1)
            let second = Task { await store.hydrate(scoring: .standard) }
            await api.waitForRequests(2)
            await api.complete(1, .success(latest))
            await second.value
            await api.complete(0, result)
            await first.value
            XCTAssertEqual(store.weeks, [99])
            XCTAssertEqual(cache.data, latest)
            XCTAssertFalse(store.isStale)
            XCTAssertNil(store.errorMessage)
        }
    }

    func testEarlierHydrationFailureDoesNotEndCurrentLoading() async throws {
        let api = ControlledAPI()
        let store = SnapshotStore(api: api, cache: MemorySnapshotCache())
        let first = Task { await store.hydrate(scoring: .ppr) }
        await api.waitForRequests(1)
        let second = Task { await store.hydrate(scoring: .ppr) }
        await api.waitForRequests(2)
        await api.complete(0, .failure(.http(500)))
        await first.value
        XCTAssertTrue(store.isLoading)
        XCTAssertNil(store.errorMessage)
        await api.complete(1, .success(try fixture("snapshot")))
        await second.value
        XCTAssertFalse(store.isLoading)
        XCTAssertTrue(store.hasData)
    }

    func testRefreshSupersedesPendingLiveResult() async throws {
        let snapshot = try fixture("snapshot")
        let live = try fixture("predictions_qb_w1")
        for refreshSnapshot in [true, false] {
            for result in [Result<Data, APIError>.success(live), .failure(.http(500))] {
                let api = ControlledAPI()
                let store = SnapshotStore(api: api, cache: MemorySnapshotCache())
                let first = Task { await store.hydrate(scoring: .standard) }
                await api.waitForRequests(1)
                await api.complete(0, .failure(.http(404)))
                await api.waitForRequests(2)
                let refresh = Task { await store.hydrate(scoring: .standard) }
                await api.waitForRequests(3)
                if refreshSnapshot {
                    await api.complete(2, .success(snapshot))
                } else {
                    await api.complete(2, .failure(.http(404)))
                    await api.waitForRequests(4)
                    await api.complete(3, .success(Data(#"{"players":[],"total":0,"scoring":"standard","degraded_positions":[]}"#.utf8)))
                }
                await refresh.value
                let expected = store.players(.standard)
                let weeks = store.weeks
                XCTAssertEqual(expected.isEmpty, !refreshSnapshot)
                await api.complete(1, result)
                await first.value
                XCTAssertEqual(store.usingSnapshot, refreshSnapshot)
                XCTAssertEqual(store.players(.standard), expected)
                XCTAssertEqual(store.weeks, weeks)
                XCTAssertNil(store.errorMessage)
                XCTAssertFalse(store.isStale)
            }
        }
    }

    func testFailedRefreshKeepsNewerLiveDataOverOldDiskSnapshot() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let cache = SnapshotCache(directory: directory)
        cache.save(try fixture("snapshot"))
        XCTAssertNotNil(cache.load())
        let live = try fixture("predictions_qb_w1")
        let api = ScriptedAPI([.failure(.http(404)), .success(live), .failure(.http(500)), .failure(.http(500))])
        let store = SnapshotStore(api: api, cache: cache)
        await store.hydrate(scoring: .ppr)
        await store.hydrate(scoring: .ppr)
        XCTAssertEqual(store.players(.ppr), try JSONDecoder().decode(PredictionsResponse.self, from: live).players)
        XCTAssertTrue(store.isStale)
    }

    func testPendingSnapshotFallbackUsesLatestSelectedScoring() async throws {
        let api = ControlledAPI()
        let store = SnapshotStore(api: api, cache: MemorySnapshotCache(try fixture("snapshot")))
        let hydration = Task { await store.hydrate(scoring: .ppr) }
        await api.waitForRequests(1)
        await store.ensureLive(.standard)
        await api.complete(0, .failure(.http(404)))
        await api.waitForRequests(2)
        let scoring = await api.scoring(1)
        XCTAssertEqual(scoring, "standard")
        let live = try fixture("predictions_qb_w1")
        await api.complete(1, .success(live))
        await hydration.value
        XCTAssertFalse(store.players(.standard).isEmpty)
        XCTAssertTrue(store.players(.ppr).isEmpty)
        XCTAssertFalse(store.usingSnapshot)
    }

    func testNewLiveGenerationDoesNotReuseAnotherFormatsOlderRows() async throws {
        let live = try fixture("predictions_qb_w1")
        let api = ScriptedAPI([.failure(.http(404)), .success(live), .failure(.http(404)), .success(live)])
        let store = SnapshotStore(api: api, cache: MemorySnapshotCache())
        await store.hydrate(scoring: .ppr)
        XCTAssertFalse(store.players(.ppr).isEmpty)
        await store.hydrate(scoring: .standard)
        XCTAssertFalse(store.players(.standard).isEmpty)
        XCTAssertTrue(store.players(.ppr).isEmpty)
    }

    func testInactiveScoringFailureCannotInvalidateCurrentLiveRows() async throws {
        let api = ControlledAPI()
        let store = SnapshotStore(api: api, cache: MemorySnapshotCache())
        let hydration = Task { await store.hydrate(scoring: .ppr) }
        await api.waitForRequests(1)
        await api.complete(0, .failure(.http(404)))
        await api.waitForRequests(2)
        let standard = Task { await store.ensureLive(.standard) }
        await api.waitForRequests(3)
        await api.complete(2, .success(try fixture("predictions_qb_w1")))
        await standard.value
        await api.complete(1, .failure(.http(500)))
        await hydration.value
        XCTAssertFalse(store.players(.standard).isEmpty)
        XCTAssertFalse(store.isStale)
        XCTAssertNil(store.errorMessage)
    }

    func testExistingLiveModeResumesSelectedFormatAfterSnapshotRefreshFailure() async throws {
        let api = ControlledAPI()
        let store = SnapshotStore(api: api, cache: MemorySnapshotCache())
        let first = Task { await store.hydrate(scoring: .ppr) }
        await api.waitForRequests(1)
        await api.complete(0, .failure(.http(404)))
        await api.waitForRequests(2)
        let live = try fixture("predictions_qb_w1")
        await api.complete(1, .success(live))
        await first.value
        let refresh = Task { await store.hydrate(scoring: .ppr) }
        await api.waitForRequests(3)
        await store.ensureLive(.standard)
        await api.complete(2, .failure(.http(503)))
        await api.waitForRequests(4)
        let scoring = await api.scoring(3)
        XCTAssertEqual(scoring, "standard")
        await api.complete(3, .success(live))
        await refresh.value
        XCTAssertFalse(store.players(.standard).isEmpty)
        XCTAssertFalse(store.isStale)
        XCTAssertNil(store.errorMessage)
    }

    func testPlayerRequestCacheIncludesScoringAndPlayerIdentity() async throws {
        let api = ScriptedAPI(Array(repeating: .success(try fixture("player")), count: 3))
        let store = EndpointStore<PlayerDetail>(api: api)
        await store.load(.player(id: "a", scoring: .ppr))
        await store.load(.player(id: "a", scoring: .ppr))
        await store.load(.player(id: "a", scoring: .standard))
        await store.load(.player(id: "b", scoring: .standard))
        let paths = await api.paths
        XCTAssertEqual(paths, ["api/player/a", "api/player/a", "api/player/b"])
        XCTAssertNotNil(store.state.value)
    }

    func testUpcomingCancelledNavigationCanAutomaticallyReload() async {
        let api = ControlledAPI()
        let store = EndpointStore<UpcomingWeek>(api: api)
        let initial = Task { await store.load(.upcomingWeek) }
        await api.waitForRequests(1)
        initial.cancel()
        await api.complete(0, .failure(.http(500)))
        await initial.value
        guard case .loading = store.state else { return XCTFail("Cancelled loads must remain retryable") }
        let retry = Task { await store.load(.upcomingWeek) }
        await api.waitForRequests(2)
        await api.complete(1, .success(Data(#"{"available":true,"scoring":{"ppr":[]}}"#.utf8)))
        await retry.value
        guard case .ready = store.upcomingState else { return XCTFail("Expected fresh projections") }
    }

    func testUpcomingStatesAndManualRetry() async throws {
        let api = ScriptedAPI([
            .failure(.http(503)), .success(try fixture("upcoming_week")), .failure(.http(500)),
            .success(Data(#"{"available":false,"reason":"offseason"}"#.utf8)),
        ])
        let store = EndpointStore<UpcomingWeek>(api: api)
        for _ in 0..<2 {
            await store.load(.upcomingWeek, refresh: true)
            guard case .warming = store.upcomingState else { return XCTFail("Expected warming") }
        }
        await store.load(.upcomingWeek, refresh: true)
        guard case let .failed(message) = store.upcomingState else { return XCTFail("Expected an actual failure") }
        XCTAssertTrue(message.contains("500"))
        await store.load(.upcomingWeek, refresh: true)
        guard case .offseason = store.upcomingState else { return XCTFail("Expected offseason") }
    }

    func testUpcomingRefreshPreservesLastGoodRowsAndAgeUntilSuccess() async throws {
        let initial = """
        {"available":true,"week":16,
         "games":[{"home_team":"NE","away_team":"BUF","kickoff":"2026-12-26T21:30Z"}],
         "scoring":{"ppr":[{"player_id":"1","name":"Kicker","team":"NE","position":"K"}]}}
        """
        let api = ScriptedAPI([
            .success(Data(initial.utf8)),
            .failure(.http(503)),
            .success(Data(#"{"available":true,"week":17,"scoring":{"ppr":[]}}"#.utf8)),
        ])
        let store = EndpointStore<UpcomingWeek>(api: api)
        let kickoff = try XCTUnwrap(Fmt.isoDate("2026-12-26T21:30:00Z"))
        await store.refreshProjections()
        let first = store.receivedAt
        await store.refreshProjections()
        let cached = try XCTUnwrap(store.state.value)
        XCTAssertEqual(cached.week, 16)
        XCTAssertEqual(cached.slate(.ppr, now: kickoff.addingTimeInterval(-1)).players.count, 1)
        XCTAssertTrue(cached.slate(.ppr, now: kickoff).allStarted)
        XCTAssertTrue(store.refreshFailed)
        XCTAssertEqual(store.receivedAt, first)
        await store.refreshProjections()
        XCTAssertEqual(store.state.value?.week, 17)
        XCTAssertFalse(store.refreshFailed)
    }
}

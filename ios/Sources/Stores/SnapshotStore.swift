import Observation
import Foundation

/// Season Leaders data source. Snapshot-first: paint from the disk cache, fetch
/// `/api/snapshot` (all three scoring formats), and do all filtering/sorting
/// client-side (ports app.js). Falls back to live `/api/predictions` per scoring
/// when the snapshot is absent (404).
@MainActor
@Observable
final class SnapshotStore {
    private let api: any APIProviding
    private let cache: any SnapshotCaching
    private let decoder = JSONDecoder()

    var isLoading = false
    var errorMessage: String?
    var usingSnapshot: Bool { snapshot != nil }
    var isStale = false
    var weeks: [Int] = []
    var teams: [String] = []
    var degradedPositions: [String] = []

    private var snapshot: SnapshotResponse?
    private var liveCache: [ScoringFormat: [Player]] = [:]
    private var loadGeneration = 0
    private var liveModeGeneration: Int?
    private var liveCacheGeneration: Int?
    private var liveRequestSequence = 0
    private var latestScoring: ScoringFormat = .ppr

    init(api: any APIProviding = APIClient.shared, cache: any SnapshotCaching = SnapshotCache()) {
        self.api = api
        self.cache = cache
    }

    var hasData: Bool { snapshot != nil || !liveCache.isEmpty }

    func players(_ scoring: ScoringFormat) -> [Player] {
        snapshot?.players(scoring) ?? liveCache[scoring] ?? []
    }

    func hydrate(scoring: ScoringFormat) async {
        loadGeneration += 1
        let generation = loadGeneration
        latestScoring = scoring
        defer { if generation == loadGeneration { isLoading = false } }
        if !hasData { isLoading = true }
        if !hasData, let cached = cache.load() {
            applySnapshot(cached)
            isStale = true
        }
        do {
            let data = try await api.rawData(.snapshot)
            guard generation == loadGeneration else { return }
            let snap = try decoder.decode(SnapshotResponse.self, from: data)
            cache.save(data)
            liveModeGeneration = nil
            applySnapshot(snap)
            isStale = false
            errorMessage = nil
        } catch let error as APIError where error.isNotFound {
            guard generation == loadGeneration else { return }
            liveModeGeneration = generation
            await loadLive(latestScoring, generation: generation)
        } catch {
            guard generation == loadGeneration else { return }
            isStale = hasData
            errorMessage = error.localizedDescription
            if snapshot == nil, liveModeGeneration != nil {
                liveModeGeneration = generation
                await loadLive(latestScoring, generation: generation)
            }
        }
    }

    /// Live-mode only: ensure the active scoring format's rows are loaded
    /// (snapshot mode already holds all three).
    func ensureLive(_ scoring: ScoringFormat) async {
        latestScoring = scoring
        guard liveModeGeneration == loadGeneration,
              liveCacheGeneration != loadGeneration || liveCache[scoring] == nil else { return }
        await loadLive(scoring, generation: loadGeneration)
    }

    private func applySnapshot(_ snap: SnapshotResponse) {
        liveCache.removeAll()
        snapshot = snap
        weeks = snap.weeks
        teams = snap.teams
        degradedPositions = snap.degradedPositions
    }

    private func loadLive(_ scoring: ScoringFormat, generation: Int) async {
        // Only the active selection can publish. A new request supersedes all
        // earlier live requests, even after switching away and back.
        liveRequestSequence += 1
        let request = liveRequestSequence
        let result: Result<PredictionsResponse, Error>
        do {
            result = .success(try await api.get(.predictions(scoring)))
        } catch {
            result = .failure(error)
        }
        guard generation == loadGeneration, scoring == latestScoring, request == liveRequestSequence else { return }
        switch result {
        case let .success(resp):
            if liveCacheGeneration != generation {
                liveCache.removeAll()
                liveCacheGeneration = generation
            }
            liveCache[scoring] = resp.players
            snapshot = nil
            isStale = false
            degradedPositions = resp.degradedPositions
            weeks = Set(resp.players.map(\.week)).sorted()
            teams = Set(resp.players.map(\.team).filter { !$0.isEmpty }).sorted()
            errorMessage = nil
        case let .failure(error):
            isStale = hasData
            errorMessage = error.localizedDescription
        }
    }
}

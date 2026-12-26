import Foundation
import Observation

/// Generic async screen state. `failed` carries a display message (errors are
/// reduced to strings at the store boundary so views stay simple).
enum LoadState<Value> {
    case idle
    case loading
    case loaded(Value)
    case failed(String)

    var value: Value? {
        if case let .loaded(v) = self { return v }
        return nil
    }

    var errorMessage: String? {
        if case let .failed(m) = self { return m }
        return nil
    }
}

/// One scoring-independent response per screen. Retain successes on re-entry,
/// retry failures, and let an explicit refresh supersede any pending request.
@MainActor
@Observable
final class EndpointStore<Response: Decodable> {
    private let endpoint: Endpoint
    private let api: any APIProviding
    private var loadGeneration = 0

    private(set) var state: LoadState<Response> = .idle

    init(_ endpoint: Endpoint, api: any APIProviding = APIClient.shared) {
        self.endpoint = endpoint
        self.api = api
    }

    func load(refresh: Bool = false) async {
        guard !Task.isCancelled, refresh || state.value == nil else { return }
        loadGeneration += 1
        let generation = loadGeneration
        state = .loading
        do {
            let value = try await api.get(endpoint, as: Response.self)
            guard generation == loadGeneration, !Task.isCancelled else { return }
            state = .loaded(value)
        } catch {
            guard generation == loadGeneration, !Task.isCancelled else { return }
            state = .failed((error as? APIError)?.errorDescription ?? error.localizedDescription)
        }
    }
}

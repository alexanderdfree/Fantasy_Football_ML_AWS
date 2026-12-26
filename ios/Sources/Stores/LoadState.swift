import Foundation
import Observation

enum LoadState<Value> {
    case loading
    case loaded(Value)
    case failed(Error)

    var value: Value? {
        if case let .loaded(v) = self { return v }
        return nil
    }
}

/// Cache only the last successful request, including query parameters. A
/// refresh or new selection supersedes older work, even if it cannot cancel it.
@MainActor
@Observable
final class EndpointStore<Response: Decodable> {
    private let api: any APIProviding
    private var endpoint: Endpoint?
    private var generation = 0
    private(set) var state: LoadState<Response> = .loading
    private(set) var receivedAt: Date?
    private(set) var refreshFailed = false

    init(api: any APIProviding = APIClient.shared) { self.api = api }

    func load(_ request: Endpoint, refresh: Bool = false, preserveLoaded: Bool = false) async {
        guard !Task.isCancelled else { return }
        if !refresh, endpoint == request, state.value != nil { return }
        generation += 1
        let current = generation
        let keepCurrent = preserveLoaded && endpoint == request && state.value != nil
        endpoint = request
        if !keepCurrent {
            state = .loading
            receivedAt = nil
            refreshFailed = false
        }
        let result: LoadState<Response>
        do {
            result = .loaded(try await api.get(request))
        } catch {
            result = .failed(error)
        }
        guard current == generation, !Task.isCancelled else { return }
        if keepCurrent, case .failed = result {
            refreshFailed = true
            return
        }
        refreshFailed = false
        if case .loaded = result { receivedAt = Date() }
        state = result
    }
}

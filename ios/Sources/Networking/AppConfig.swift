import Foundation

/// API base URL. Set `API_BASE_URL` in `Resources/Info.plist` for your deployed
/// host (or `http://127.0.0.1:5050` for local Flask dev, host root without `/api`).
/// Falls back to the placeholder `https://fantasy.example.com` when absent.
enum AppConfig {
    static let baseURL: URL = {
        if let s = Bundle.main.object(forInfoDictionaryKey: "API_BASE_URL") as? String,
           !s.isEmpty, let u = URL(string: s) {
            return u
        }
        return URL(string: "https://fantasy.example.com")!
    }()

    static var supportURL: URL {
        baseURL.appendingPathComponent("support")
    }

    static var privacyURL: URL {
        baseURL.appendingPathComponent("privacy")
    }

    static var hostDisplayName: String {
        baseURL.host ?? "fantasy.example.com"
    }
}

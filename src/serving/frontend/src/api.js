/* Thin fetch layer over the serving JSON API. Endpoints and key names are the
 * fixed contract shared with src/serving/routes.py — do not rename fields here. */
import { contract, validateAPIResponse } from "./api-contract.js";

export async function fetchJSON(url, options) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
        // Preserve the HTTP status on the thrown error so callers can tell an
        // expected 404 (e.g. /api/player for a rookie with no backtest history)
        // apart from a real server-side failure (500, etc.) instead of
        // conflating every non-ok response into one benign fallback (#1437).
        const err = new Error(`API error: ${resp.status}`);
        err.status = resp.status;
        throw err;
    }
    const data = validateAPIResponse(url, await resp.json(), resp.headers.get(contract.version_header));
    if (data == null) throw new Error("Empty report response");
    if (data.error) throw new Error(data.error);
    if (url.startsWith("/api/timeline?") && data.schema_version !== 2) {
        throw new Error("Data is updating. Reload this page to try again.");
    }
    return data;
}

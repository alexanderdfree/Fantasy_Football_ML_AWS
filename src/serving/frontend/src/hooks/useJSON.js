import { useEffect, useState } from "react";
import { fetchJSON } from "../api.js";

// A report can opt into session caching by sharing a Map. Reuse a pending
// request across page changes, but let the next visit retry failed requests.
// A new navigation can retry the same URL (including a wiki anchor change).
export function useJSON(url, cache, navigation = url) {
    const [result, setResult] = useState(null);
    useEffect(() => {
        if (!url) return;
        const cached = cache?.get(url);
        if (cached?.data) {
            // A shared request can finish between render and this effect.
            setResult({ url, navigation, data: cached.data });
            return;
        }
        let active = true;
        setResult(null);
        const pending = cached?.pending ?? fetchJSON(url);
        cache?.set(url, { pending });
        pending.then(data => {
            cache?.set(url, { data });
            if (active) setResult({ url, navigation, data });
        }, error => {
            cache?.delete(url);
            if (active) setResult({ url, navigation, error });
        });
        return () => { active = false; };
    }, [url, cache, navigation]);

    if (result?.url === url && result?.navigation === navigation) return result;
    return cache?.get(url) ?? {};
}

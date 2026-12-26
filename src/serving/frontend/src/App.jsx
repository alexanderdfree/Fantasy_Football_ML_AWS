/* Top-level app: header, hash-routed pages, active view, player modal.
 *
 * URL state mirrors the active page so refresh, share-links, and the browser
 * back/forward buttons all behave as expected. Page links pushState; wiki
 * sub-page navigation replaceState (inside WikiView) so intra-wiki link clicks
 * don't pile up history entries. Deep-link forms: #predictions, #wiki,
 * #wiki:slug[:anchor], #history, … (unknown hashes normalize to /).
 */
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { fetchJSON } from "./api.js";
import { VALID_SCORING } from "./lib/format.js";
import { applyChartTheme } from "./lib/chartTheme.js";
import { Header } from "./Header.jsx";
import { Navigation, PageLink, PageIcon } from "./Navigation.jsx";
import { PlayerModal } from "./PlayerModal.jsx";
import { NextWeekView } from "./views/NextWeek.jsx";
import { SeasonLeadersView } from "./views/SeasonLeaders.jsx";
import { ModelPerformanceView } from "./views/ModelPerformance.jsx";
import { ComparisonView } from "./views/Comparison.jsx";
import { ArchitectureView } from "./views/Architecture.jsx";
import { WikiView } from "./views/Wiki.jsx";
import { HistoryView } from "./views/History.jsx";
import { TimelineView, ReleaseNotesView } from "./views/Timeline.jsx";
import { ModelGuideView } from "./views/ModelGuide.jsx";

// Keep existing bookmark IDs independent of the names shown in the dashboard.
const GROUPS = [
    { label: "Players", pages: [
        {
            id: "homepage", title: "Upcoming projections", View: NextWeekView,
            description: "Compare forecasts for upcoming games. Select a player to see past scores.",
            scoring: true, related: "model-guide",
        },
        {
            id: "predictions", title: "Past results", View: SeasonLeadersView,
            description: "Check projected points against actual scores for each player and week. Expand a row for individual stats.",
            scoring: true, related: "model-guide",
        },
    ] },
    { label: "Accuracy", pages: [
        {
            id: "model-performance", title: "Model accuracy", View: ModelPerformanceView,
            description: "Compare the four models on full fantasy scores. Select a position for a breakdown by stat.",
            scoring: true, related: "model-guide",
        },
        {
            id: "comparison", title: "Models vs experts", View: ComparisonView,
            description: "Compare forecasts by position and player group using Full PPR and the stats all sources project.",
            related: "timeline",
        },
        {
            id: "timeline", title: "Weekly accuracy", View: TimelineView,
            description: "Review each week of the regular season. Models and experts are scored on the same players and stats.",
            scoring: true, related: "releases",
        },
    ] },
    { label: "Models", pages: [
        {
            id: "model-guide", title: "Model guide", View: ModelGuideView,
            description: "Each model predicts NFL stats for a specific position. The same scoring rules turn those stats into fantasy points.",
            related: "model-architecture",
        },
        {
            id: "model-architecture", title: "Model architecture", View: ArchitectureView,
            description: "Inspect network layers, training settings and inputs by position. “Configured fallback” marks rows without saved model details.",
            related: "model-guide",
        },
    ] },
    { label: "Project", pages: [
        {
            id: "history", title: "Training runs", View: HistoryView,
            description: "Compare errors in raw NFL stats across training runs, newest first. Scoring changes point equivalents in detailed mode.",
            scoring: true, related: "releases",
        },
        {
            id: "releases", title: "Release notes", View: ReleaseNotesView,
            description: "See what changed in each major model update and the scores recorded at release.",
            related: "history",
        },
        {
            id: "wiki", title: "Project wiki", View: WikiView,
            description: "Browse project documentation, research notes and engineering decisions.",
            related: "model-guide",
        },
    ] },
];
const PAGES = new Map(GROUPS.flatMap(({ pages }) => pages.map((page) => [page.id, page])));

function viewFromHash(hash) {
    if (!hash || hash === "#") return "homepage";
    if (hash.startsWith("#wiki:") || hash === "#wiki") return "wiki";
    const v = hash.slice(1);
    return PAGES.has(v) ? v : "homepage";
}

function hashForView(view) {
    if (view === "homepage") return "";
    return `#${view}`;
}

export function App() {
    const [view, setView] = useState(() => viewFromHash(location.hash));
    const [scoring, setScoring] = useState(() => {
        try {
            const stored = localStorage.getItem("scoringFormat");
            return VALID_SCORING.includes(stored) ? stored : "ppr";
        } catch (_e) { return "ppr"; }
    });
    const [searchInput, setSearchInput] = useState("");
    const [search, setSearch] = useState("");
    const [theme, setTheme] = useState(() => (
        document.documentElement.getAttribute("data-theme") === "oled" ? "oled" : "midnight"
    ));
    const [modal, setModal] = useState(null); // { playerId, fallback }
    const menuRef = useRef(null);
    const headingRef = useRef(null);
    const focusHeading = useRef(false);
    const page = PAGES.get(view);
    const playerPage = view === "homepage" || view === "predictions";
    const { View } = page;
    const related = PAGES.get(page.related);
    // Snapshot-first bootstrap (zero server compute; falls back to the live API).
    const bootstrapStarted = useRef(false);
    const [bootstrap, setBootstrap] = useState({
        ready: false, usingSnapshot: false, snapshotData: null, weeks: [], teams: [], degraded: [],
    });

    // Debounce the header search (300ms, matching the vanilla app).
    const searchTimer = useRef(null);
    const onSearch = (value) => {
        setSearchInput(value);
        clearTimeout(searchTimer.current);
        searchTimer.current = setTimeout(() => setSearch(value), 300);
    };

    // Preload past results on either player page. Direct visits to the guide
    // and other reports don't need the full player snapshot. The request is
    // owned by App so leaving a player page doesn't discard a pending result.
    useEffect(() => {
        if (!playerPage || bootstrapStarted.current) return;
        bootstrapStarted.current = true;
        (async () => {
            try {
                const snap = await fetchJSON("/api/snapshot");
                if (snap && snap.scoring) {
                    // Teams aren't carried in the snapshot payload — derive them
                    // from the rows we already have (scoring-invariant).
                    const teams = [...new Set((snap.scoring.ppr || []).map((p) => p.team).filter(Boolean))].sort();
                    setBootstrap({
                        ready: true,
                        usingSnapshot: true,
                        snapshotData: snap,
                        weeks: snap.weeks || [],
                        teams,
                        degraded: snap.degraded_positions || [],
                    });
                    return;
                }
            } catch (_e) {
                // 404 or network error — fall through to the live API path.
            }
            try {
                const [weeksData, teamsData] = await Promise.all([
                    fetchJSON("/api/weeks").catch(() => ({ weeks: [] })),
                    fetchJSON("/api/teams").catch(() => ({ teams: [] })),
                ]);
                setBootstrap({
                    ready: true,
                    usingSnapshot: false,
                    snapshotData: null,
                    weeks: weeksData.weeks || [],
                    teams: teamsData.teams || [],
                    degraded: [],
                });
            } catch (_e) {
                setBootstrap((b) => ({ ...b, ready: true }));
            }
        })();
    }, [playerPage]);

    // Routing: normalize the initial hash, follow back/forward.
    useEffect(() => {
        const expected = view === "wiki" && location.hash.startsWith("#wiki") ? location.hash : hashForView(view);
        if ((location.hash || "") !== expected) {
            history.replaceState(null, "", location.pathname + location.search + expected);
        }
        const onPop = () => {
            menuRef.current.close();
            setView(viewFromHash(location.hash));
        };
        window.addEventListener("popstate", onPop);
        return () => window.removeEventListener("popstate", onPop);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const activateView = useCallback((next) => {
        menuRef.current.close();
        const newHash = next === "wiki" && location.hash.startsWith("#wiki:") ? location.hash : hashForView(next);
        if ((location.hash || "") !== newHash) {
            history.pushState(null, "", location.pathname + location.search + newHash);
        }
        focusHeading.current = next !== view;
        if (!focusHeading.current) headingRef.current.focus({ preventScroll: true });
        setView(next);
        window.scrollTo(0, 0);
    }, [view]);

    useLayoutEffect(() => {
        document.title = `${page.title} · Fantasy Football Predictor`;
        if (focusHeading.current) {
            headingRef.current.focus({ preventScroll: true });
            focusHeading.current = false;
        }
    }, [page]);

    const onToggleTheme = useCallback(() => {
        setTheme((prev) => {
            const next = prev === "oled" ? "midnight" : "oled";
            if (next === "oled") document.documentElement.setAttribute("data-theme", "oled");
            else document.documentElement.removeAttribute("data-theme");
            try { localStorage.setItem("ffp-theme", next); } catch (_e) { /* private mode */ }
            applyChartTheme();
            return next;
        });
    }, []);

    const onScoring = useCallback((next) => {
        setScoring(next);
        try { localStorage.setItem("scoringFormat", next); } catch (_e) { /* non-fatal */ }
    }, []);

    const openPlayer = useCallback((playerId, fallback = null) => {
        setModal({ playerId, fallback });
    }, []);
    const closeModal = useCallback(() => setModal(null), []);

    return (
        <>
            <Header
                theme={theme}
                onToggleTheme={onToggleTheme}
                onOpenMenu={(event) => {
                    // WebKit doesn't focus a clicked button. Give the native
                    // dialog an opener to return to on Escape or dismissal.
                    event.currentTarget.focus({ preventScroll: true });
                    menuRef.current.showModal();
                    menuRef.current.querySelector('[aria-current="page"]').focus();
                }}
                scoring={page.scoring ? scoring : null}
                onScoring={onScoring}
                search={playerPage ? searchInput : null}
                onSearch={onSearch}
            />
            <div className="dashboard-layout">
                <Navigation groups={GROUPS} view={view} activateView={activateView} menuRef={menuRef} />
                <main className="main-content" aria-labelledby="page-title">
                    <div className="page-heading">
                        <h2 id="page-title" ref={headingRef} tabIndex={-1}>{page.title}</h2>
                        <PageLink className="related-page" view={related.id} activateView={activateView}>
                            <PageIcon view={related.id} />
                            {related.title}
                        </PageLink>
                        <p>{page.description}</p>
                    </div>
                    <View scoring={scoring} search={search} theme={theme} onPlayer={openPlayer}
                        activateView={activateView} bootstrap={bootstrap} />
                </main>
            </div>
            {modal && (
                <PlayerModal
                    playerId={modal.playerId}
                    fallback={modal.fallback}
                    scoring={scoring}
                    theme={theme}
                    onClose={closeModal}
                />
            )}
        </>
    );
}

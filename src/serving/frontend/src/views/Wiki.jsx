/* Intra-wiki navigation replaces the hash only after the requested document
 * is ready. App owns the history entries between dashboard views. */
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useJSON } from "../hooks/useJSON.js";
import { parseWikiHash, wikiLinkTarget } from "../lib/wikiLinks.js";

const wikiCache = new Map();
let wikiCurrentSlug = null;

function currentDocument() {
    const target = parseWikiHash(location.hash);
    return { slug: target?.slug || wikiCurrentSlug || "architecture", anchor: target?.anchor };
}

export function WikiView() {
    const [target, setTarget] = useState(currentDocument);
    const [activeSlug, setActiveSlug] = useState(wikiCurrentSlug);
    const contentRef = useRef(null);
    const { data: items, error: indexError } = useJSON("/api/wiki/index", wikiCache);
    const url = items ? `/api/wiki/${encodeURIComponent(target.slug)}` : null;
    const { data: page, error } = useJSON(url, wikiCache, target);

    useEffect(() => {
        const onPop = () => {
            if (location.hash.startsWith("#wiki")) setTarget(currentDocument());
        };
        window.addEventListener("popstate", onPop);
        return () => window.removeEventListener("popstate", onPop);
    }, []);

    // A new target also re-scrolls a cached document on same-slug clicks.
    useLayoutEffect(() => {
        if (!page) return;
        const { slug, anchor } = target;
        wikiCurrentSlug = slug;
        setActiveSlug(slug);
        const hash = anchor ? `#wiki:${slug}:${anchor}` : `#wiki:${slug}`;
        if (location.hash !== hash) history.replaceState(null, "", hash);
        const heading = anchor && document.getElementById(anchor);
        if (heading) heading.scrollIntoView({ behavior: "auto", block: "start" });
        else contentRef.current.scrollTop = 0;
    }, [page, target]);

    // Group sidebar items by .group, preserving the index's insertion order.
    const groups = useMemo(() => {
        const m = new Map();
        (items || []).forEach((item) => {
            if (!m.has(item.group)) m.set(item.group, []);
            m.get(item.group).push(item);
        });
        return Array.from(m.entries());
    }, [items]);

    const onSidebarClick = (e, slug) => {
        e.preventDefault();
        setTarget({ slug });
    };

    // Keep local heading links in the Wiki route too: native #heading navigation
    // would otherwise activate App's unknown-route homepage fallback.
    const onContentClick = (e) => {
        const a = e.target.closest("a");
        if (!a) return;
        const href = a.getAttribute("href") || "";
        const link = wikiLinkTarget(href, target.slug);
        if (!link && href !== "#") return;
        e.preventDefault();
        if (link) setTarget(link);
    };

    return (
        <section id="view-wiki" className="view active">
            <div className="wiki-layout">
                <aside className="wiki-sidebar" id="wiki-sidebar" aria-label="Documentation index">
                    {!items && !indexError && <p className="arch-loading">Loading documentation…</p>}
                    {indexError && <p className="arch-error">Failed to load index: {indexError.message}</p>}
                    {items && groups.map(([group, entries]) => (
                        <div className="wiki-sidebar-group" key={group}>
                            <h3 className="wiki-sidebar-heading">{group}</h3>
                            <ul className="wiki-sidebar-list">
                                {entries.map((item) => (
                                    <li key={item.slug}>
                                        <a
                                            href={`#wiki:${item.slug}`}
                                            className={"wiki-sidebar-link" + (item.slug === activeSlug ? " active" : "")}
                                            data-slug={item.slug}
                                            onClick={(e) => onSidebarClick(e, item.slug)}
                                        >
                                            {item.name}
                                        </a>
                                    </li>
                                ))}
                            </ul>
                        </div>
                    ))}
                </aside>
                {page ? (
                    <article
                        className="wiki-content"
                        id="wiki-content"
                        ref={contentRef}
                        onClick={onContentClick}
                        /* Server-rendered, bleach-sanitized HTML — safe by contract. */
                        dangerouslySetInnerHTML={{ __html: page.html }}
                    />
                ) : (
                    <article className="wiki-content" id="wiki-content" ref={contentRef}>
                        {items && !error && <p className="arch-loading">Loading…</p>}
                        {error && <p className="arch-error">Failed to load: {error.message}</p>}
                        {!items && <p className="arch-loading">Select a document.</p>}
                    </article>
                )}
            </div>
        </section>
    );
}

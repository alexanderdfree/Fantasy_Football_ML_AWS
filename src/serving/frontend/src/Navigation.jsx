import { useLayoutEffect, useRef } from "react";

/* Inline icons inherit the navigation and theme colors. */
const ICONS = {
    homepage: "M4 5h16v16H4z M8 3v4m8-4v4M4 10h16M9 15h6m-3-3 3 3-3 3",
    rosters: "M15 21v-2a5 5 0 0 0-5-5H7a5 5 0 0 0-5 5v2M12 7a3.5 3.5 0 1 0-7 0 3.5 3.5 0 1 0 7 0M16 4a3.5 3.5 0 0 1 0 7m1 3a6 6 0 0 1 5 6",
    predictions: "M4 4h16v16H4z M4 9h16M10 9v11M4 14h16",
    "season-accuracy": "M3 5h18v16H3z M8 3v4m8-4v4M3 10h18M8 15l3 3 5-5",
    "model-performance": "M4 20V10h3v10z M11 20V4h3v16z M18 20v-7h3v7z",
    comparison: "M12 4v16m-4 0h8M3 7h18M6 7l-4 8h8L6 7Zm12 0-4 8h8l-4-8Z",
    timeline: "M3 18l6-7 4 3 8-10M15 4h6v6",
    "model-guide": "M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1v14",
    "model-architecture": "M12 3 2 8l10 5 10-5-10-5Zm-10 9 10 5 10-5M2 16l10 5 10-5",
    history: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v5l4 2",
    releases: "M3 4h10l9 9-9 9-10-10zM8 8a1 1 0 1 0 0 2 1 1 0 0 0 0-2Z",
    wiki: "M5 3h10l5 5v13H5zM14 3v6h6M9 13h7m-7 4h5",
    menu: "M3 6h18M3 12h18M3 18h18",
    close: "M5 5l14 14M5 19 19 5",
};

export function PageIcon({ view }) {
    return (
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
            strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d={ICONS[view]} />
        </svg>
    );
}

// Only the offline shell opens the guide at its bare URL. Give projections a
// distinct bookmark there, and keep the Flask homepage at the site root.
export function hashForView(view) {
    if (view === "homepage" && !document.documentElement.hasAttribute("data-offline-preview")) return "";
    return `#${view}`;
}

export function PageLink({ view, activateView, ...props }) {
    const onClick = (event) => {
        if (event.button !== 0 || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
        event.preventDefault();
        activateView(view);
    };
    return <a href={hashForView(view) || location.pathname + location.search} onClick={onClick} {...props} />;
}

export function Navigation({ groups, view, activateView, menuRef }) {
    const sidebarRef = useRef(null);
    // A short desktop window may need to scroll the sidebar on Back or a deep
    // link. Leave the document's scroll restoration to the browser.
    useLayoutEffect(() => {
        const nav = sidebarRef.current.querySelector("nav");
        const observer = new ResizeObserver(() => {
            const bounds = nav.getBoundingClientRect();
            const active = nav.querySelector('[aria-current="page"]').getBoundingClientRect();
            if (active.top < bounds.top) nav.scrollTop -= bounds.top - active.top;
            else if (active.bottom > bounds.bottom) nav.scrollTop += active.bottom - bounds.bottom;
        });
        observer.observe(nav);
        return () => observer.disconnect();
    }, [view]);

    const links = (
        <nav className="page-nav" aria-label="Main navigation">
            {groups.map(({ label, pages }) => (
                <div className="nav-group" key={label} role="group" aria-label={label}>
                    <div className="nav-label">{label}</div>
                    {pages.map((page) => (
                        <PageLink key={page.id} view={page.id} activateView={activateView}
                            aria-current={page.id === view ? "page" : undefined}>
                            <PageIcon view={page.id} />
                            {page.title}
                        </PageLink>
                    ))}
                </div>
            ))}
        </nav>
    );
    return (
        <>
            <div className="dashboard-sidebar" ref={sidebarRef}>{links}</div>
            <dialog className="page-menu" id="page-menu" aria-label="Dashboard pages" ref={menuRef}
                onClick={(event) => { if (event.target === event.currentTarget) menuRef.current.close(); }}>
                <div className="page-menu-header">
                    Dashboard
                    <button type="button" className="menu-button" aria-label="Close navigation" onClick={() => menuRef.current.close()}>
                        <PageIcon view="close" />
                    </button>
                </div>
                {links}
            </dialog>
        </>
    );
}

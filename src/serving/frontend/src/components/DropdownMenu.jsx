import React from "react";

// Both filter menus use right-aligned checkbox lists that stay open on toggle.
export function DropdownMenu({ label, items, value, onChange, id }) {
    const [open, setOpen] = React.useState(false);
    const ref = React.useRef(null);

    React.useEffect(() => {
        if (!open) return undefined;
        const onDoc = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
        const onKey = (e) => { if (e.key === "Escape") setOpen(false); };
        document.addEventListener("mousedown", onDoc);
        document.addEventListener("keydown", onKey);
        return () => {
            document.removeEventListener("mousedown", onDoc);
            document.removeEventListener("keydown", onKey);
        };
    }, [open]);

    const toggle = (v) => {
        const set = new Set(value);
        if (set.has(v)) set.delete(v); else set.add(v);
        onChange([...set]);
    };

    const count = items.filter((it) => value.includes(it.value)).length;

    return (
        <div className="filter-group">
            <label htmlFor={id}>{label}</label>
            <div className="dropdown-menu" ref={ref}>
                <button
                    type="button"
                    id={id}
                    className={open ? "dropdown-trigger open" : "dropdown-trigger"}
                    aria-haspopup="true"
                    aria-expanded={open}
                    onClick={() => setOpen((o) => !o)}
                >
                    <span className="dropdown-trigger-label">{label}</span>
                    <span className="dropdown-count">{count}/{items.length}</span>
                    <svg className="dropdown-caret" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                        <path d="M8 11L3 6h10z" />
                    </svg>
                </button>
                {open && (
                    <div className="dropdown-panel" role="group">
                        <div className="dropdown-header">Show {label.toLowerCase()}</div>
                        {items.map((it) => {
                            const checked = value.includes(it.value);
                            return (
                                <label key={it.value} className={it.disabled ? "dropdown-item is-locked" : "dropdown-item"}>
                                    <input
                                        type="checkbox"
                                        checked={checked}
                                        disabled={it.disabled}
                                        onChange={() => !it.disabled && toggle(it.value)}
                                    />
                                    <span className="dropdown-check" aria-hidden="true">
                                        <svg viewBox="0 0 12 12" fill="none">
                                            <path d="M2.5 6.4L4.8 8.8 9.5 3.6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                                        </svg>
                                    </span>
                                    <span className="dropdown-item-label">{it.label}</span>
                                    {it.disabled && <span className="dropdown-lock">locked</span>}
                                </label>
                            );
                        })}
                    </div>
                )}
            </div>
        </div>
    );
}

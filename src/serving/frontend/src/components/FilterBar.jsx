/* Next Week and Season Leaders share auto-fit filters. The hidden row measures
 * each control at intrinsic width. Manual picks override the fit until unmount. */
import { useEffect, useMemo, useRef, useState } from "react";
import { useFilterFit } from "../hooks/useFilterFit.js";
import { AGE_BUCKETS, DEFAULT_FILTERS } from "../lib/predictionFilters.js";
import { PillGroup } from "./common.jsx";
import { DropdownMenu } from "./DropdownMenu.jsx";

const POSITIONS = ["ALL", "QB", "RB", "WR", "TE", "FLEX", "K", "DST"];

export function FilterBar({
    filters, setFilters, rows, weeks, positions, badge, onFilterChange,
    columns, visibleKeys, onColumnsChange,
}) {
    const upcoming = weeks == null;
    const teams = useMemo(() => [...new Set(rows.map((p) => p.team).filter(Boolean))].sort(), [rows]);
    const hasAge = useMemo(() => rows.some((p) => p.age != null), [rows]);
    const items = [{ value: "position", label: "Position" }];
    if (!upcoming) items.push({ value: "week", label: "Week" });
    items.push({ value: "team", label: "Team" });
    if (hasAge) items.push({ value: "age", label: "Age" }, { value: "rookieOnly", label: "Class" });
    items.push({ value: "minPts", label: "Min Proj. Pts" });

    const keys = items.map((i) => i.value);
    const { rowRef, measureRef, fit } = useFilterFit(keys.length);
    const [manual, setManual] = useState(null);
    const visible = manual || keys.slice(0, fit);
    const previousKeys = useRef(keys);
    const keySignature = keys.join("|");

    function change(key, value) {
        setFilters({ ...filters, [key]: value });
        onFilterChange?.();
    }

    function reset(key) {
        const value = DEFAULT_FILTERS[key];
        setFilters((prev) => prev[key] === value ? prev : { ...prev, [key]: value });
    }

    useEffect(() => {
        // A data change can remove Age/Class even in manual mode. Neither
        // dropped nor auto-hidden controls should keep rejecting rows.
        previousKeys.current.filter((key) => !keys.includes(key)).forEach(reset);
        previousKeys.current = keys;
        if (!manual) keys.slice(fit).forEach(reset);
    }, [fit, manual, keySignature]);

    const onFiltersChange = (next) => {
        visible.filter((key) => !next.includes(key)).forEach(reset);
        setManual(keys.filter((key) => next.includes(key)));
    };

    const positionOptions = POSITIONS.map((value) => {
        const disabled = upcoming && ["K", "DST"].includes(value) && !positions?.includes(value);
        return {
            value, label: value === "ALL" ? "All" : value, disabled,
            title: disabled ? "Unavailable in this projection update" : undefined,
        };
    });
    // The last available kicker or defense can disappear at kickoff.
    const selectionDisabled = positionOptions.some(option => option.disabled && option.value === filters.position);
    useEffect(() => {
        if (selectionDisabled) reset("position");
    }, [selectionDisabled]);

    const columnItems = columns.filter((c) => c.key !== "rank").map((c) => ({
        value: c.key, label: c.label, disabled: c.always,
    }));

    function control({ value: key, label }, measure) {
        const base = key === "minPts"
            ? (upcoming ? "homepage-min-points" : "min-points-filter")
            : (upcoming ? "homepage-" : "") + key + "-filter";
        const id = measure ? base + "-m" : base;
        const field = { id, value: filters[key], onChange: (e) => change(key, e.target.value) };
        let input;
        switch (key) {
            case "position":
                input = <PillGroup id={measure ? undefined : id} options={positionOptions}
                    value={filters.position} onChange={(value) => change(key, value)} />;
                break;
            case "rookieOnly":
                input = (
                    <div className="pill-group">
                        <button type="button" className={filters.rookieOnly ? "pill active" : "pill"}
                            onClick={() => change(key, !filters.rookieOnly)}>Rookies</button>
                    </div>
                );
                break;
            case "minPts":
                input = <input {...field} type="number" className="text-field" min="0"
                    step="any" placeholder="0" inputMode="decimal" />;
                break;
            default:
                input = (
                    <select {...field} className="field-select">
                        {key === "week" && <option value="ALL">All Weeks</option>}
                        {key === "week" && weeks.map((w) => <option key={w} value={w}>Week {w}</option>)}
                        {key === "team" && <option value="ALL">All Teams</option>}
                        {key === "team" && teams.map((t) => <option key={t} value={t}>{t}</option>)}
                        {key === "age" && AGE_BUCKETS.map((b) => <option key={b.value} value={b.value}>{b.label}</option>)}
                    </select>
                );
        }
        return (
            <div key={key} className="filter-group">
                <label htmlFor={key === "position" || key === "rookieOnly" ? undefined : id}>{label}</label>
                {input}
            </div>
        );
    }

    function row(measure) {
        return (
            <div className={measure ? "filters-row filters-row--measure" : "filters-row"}
                ref={measure ? measureRef : rowRef} aria-hidden={measure || undefined}>
                {items.filter((i) => measure || visible.includes(i.value)).map((i) => control(i, measure))}
                <div className="filter-menus">
                    {badge != null && <span className="meta-badge">{badge}</span>}
                    <DropdownMenu
                        label="Columns"
                        id={measure || upcoming ? undefined : "column-filter-button"}
                        items={columnItems}
                        value={["player", ...visibleKeys]}
                        onChange={(next) => onColumnsChange(new Set(next.filter((k) => k !== "player")))}
                    />
                    <DropdownMenu label="Filters" items={items} value={visible} onChange={onFiltersChange} />
                </div>
            </div>
        );
    }

    return <div className="filters-bar">{row(false)}{row(true)}</div>;
}

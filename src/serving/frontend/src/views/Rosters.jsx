import { useEffect, useRef, useState } from "react";
import { fetchJSON } from "../api.js";
import { TeamLabel } from "../components/TeamLabel.jsx";
import { Pagination, PosBadge } from "../components/common.jsx";

const PAGE_SIZE = 50;

function groupLabel(player) {
    return player.status.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/^./, (c) => c.toUpperCase());
}

function mobileDetails(player) {
    return [
        groupLabel(player),
        player.depth_rank != null && `Depth ${player.depth_rank}`,
        player.injury_status,
        player.inactive && "Game-day inactive",
    ].filter(Boolean).join(" · ");
}

function RosterTable({ rows }) {
    const tableRef = useRef(null);
    const [page, setPage] = useState(1);
    const pages = Math.ceil(rows.length / PAGE_SIZE);
    const current = Math.min(page, pages);
    if (!rows.length) return <p role="status">No players match your filters.</p>;
    return (
        <>
            <div className="table-container" ref={tableRef}>
                <table className="roster-table" aria-label="NFL rosters">
                    <thead>
                        <tr>
                            <th>Player</th><th>Team</th><th>Position</th><th>Group</th>
                            <th>Depth</th><th>Injury report</th><th>Inactive</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows.slice((current - 1) * PAGE_SIZE, current * PAGE_SIZE).map((p) => (
                            <tr key={`${p.team}-${p.espn_id}`}>
                                <td className="player-name">
                                    {p.name}
                                    <span className="roster-details">{mobileDetails(p)}</span>
                                </td>
                                <td><TeamLabel abbr={p.team} /></td>
                                <td><PosBadge position={p.position} /></td>
                                <td>{groupLabel(p)}</td>
                                <td>{p.depth_rank ?? "—"}</td>
                                <td>{p.injury_status || "—"}</td>
                                <td>{p.inactive == null ? "—" : p.inactive ? "Yes" : "No"}</td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
            <Pagination page={current} totalPages={pages} onChange={(next) => {
                setPage(next);
                tableRef.current.scrollIntoView({ block: "start" });
            }} />
        </>
    );
}

export function RostersView({ search }) {
    const [directory, setDirectory] = useState(null);
    const [failed, setFailed] = useState(false);
    const [pending, setPending] = useState(true);
    const [team, setTeam] = useState("");
    const [position, setPosition] = useState("");
    const refresh = () => setPending(true);

    useEffect(() => {
        if (!pending) {
            const timer = setTimeout(refresh, 60000);
            return () => clearTimeout(timer);
        }
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 20000);
        let active = true;
        fetchJSON("/api/rosters", { signal: controller.signal }).then((data) => {
            if (!active) return;
            setDirectory(data);
            setPosition((selected) => data.players.some((p) => p.position === selected) ? selected : "");
            setTeam((selected) => data.players.some((p) => p.team === selected) ? selected : "");
            setFailed(false);
        }, () => {
            if (active) setFailed(true);
        }).finally(() => { if (active) setPending(false); });
        return () => {
            active = false;
            clearTimeout(timeout);
            controller.abort();
        };
    }, [pending]);

    const button = <button type="button" className="pill" disabled={pending} onClick={refresh}>
        {pending ? "Refreshing…" : "Refresh"}
    </button>;
    if (!directory) return (
        <div role="status" className="results-info">
            {failed ? "NFL rosters are unavailable. " : "Loading rosters… "}{failed && button}
        </div>
    );

    const { players, season, week, as_of } = directory;
    const teams = [...new Set(players.map((p) => p.team))].sort();
    const positions = [...new Set(players.map((p) => p.position))].sort();
    const query = search.trim().toLowerCase();
    const rows = players.filter((p) => (!team || p.team === team) && (!position || p.position === position)
        && `${p.name} ${p.team} ${p.position}`.toLowerCase().includes(query))
        .sort((a, b) => a.name.localeCompare(b.name));
    const unmapped = players.filter((p) => !p.player_id).length;
    return (
        <section aria-label="Roster directory">
            {(failed || directory.refresh_failed || directory.stale) && (
                <div role="status" className="degraded-banner">
                    {directory.stale ? "These rosters are out of date." : "Refresh failed. Showing the last available rosters."}
                </div>
            )}
            <div className="filters-bar">
                <div className="roster-filters">
                    <div className="filter-group">
                        <label htmlFor="roster-team">Team</label>
                        <select id="roster-team" value={team} onChange={(e) => setTeam(e.target.value)}>
                            <option value="">All teams</option>
                            {teams.map((t) => <option key={t}>{t}</option>)}
                        </select>
                    </div>
                    <div className="filter-group">
                        <label htmlFor="roster-position">Position</label>
                        <select id="roster-position" value={position} onChange={(e) => setPosition(e.target.value)}>
                            <option value="">All positions</option>
                            {positions.map((p) => <option key={p}>{p}</option>)}
                        </select>
                    </div>
                    {button}
                </div>
                <div className="results-info">
                    {season} Week {week} · {teams.length} teams · Updated <time dateTime={as_of}>{new Date(as_of).toLocaleString()}</time>
                    {unmapped > 0 && ` · ${unmapped} without a verified NFL ID`}
                </div>
            </div>
            <div className="results-info" role="status">
                {rows.length.toLocaleString()} of {players.length.toLocaleString()} players
                <span className="roster-key"> · A dash means no report or rank is available.</span>
            </div>
            <RosterTable rows={rows} key={`${query}|${team}|${position}`} />
        </section>
    );
}

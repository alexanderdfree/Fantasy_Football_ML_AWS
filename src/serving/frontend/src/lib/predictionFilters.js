import { contract } from "../api-contract.js";

export const SHORT_LABELS = { ridge: "Ridge", nn: "NN", attn_nn: "Attn NN", lgbm: "LGBM" };
export const SOURCE_LABELS = {
    ridge: "Ridge", nn: "Neural Net", attn_nn: "Attention NN", lgbm: "LightGBM",
    nflcom: "NFL.com", rotowire: "RotoWire", espn: "ESPN",
};
export const MODEL_COLUMNS = contract.model_sources.map(key => ({
    key, label: SHORT_LABELS[key], cls: `${key.replaceAll("_", "-")}-col`,
}));

export const DEFAULT_FILTERS = {
    position: "ALL", week: "ALL", team: "ALL", age: "ALL", rookieOnly: false, minPts: "",
};

export const AGE_BUCKETS = [
    { value: "ALL", label: "All Ages", test: () => true },
    { value: "u25", label: "Under 25", test: (a) => a != null && a < 25 },
    { value: "25_28", label: "25–28", test: (a) => a != null && a >= 25 && a <= 28 },
    { value: "29_31", label: "29–31", test: (a) => a != null && a >= 29 && a <= 31 },
    { value: "32p", label: "32 & up", test: (a) => a != null && a >= 32 },
];

export const PLAYER_COLUMNS = [
    { key: "player", label: "Player", cls: "col-player", sort: "name", always: true },
    { key: "position", label: "Pos", cls: "col-pos", sort: "position" },
    { key: "team", label: "Team", cls: "col-team", sort: "team" },
];

export const SEASON_FORECASTS = [
    ...MODEL_COLUMNS,
    ...["nflcom", "rotowire"].map(key => ({ key, label: SOURCE_LABELS[key], cls: `${key}-col`, expert: true })),
].map(({ key, label, cls, expert }) => ({
    source: key, key: `${key}_pred`, label, cls: `col-pred ${cls}`, sort: `${key}_pred`, expert,
}));
export const UPCOMING_FORECASTS = [
    ...SEASON_FORECASTS,
    { key: "espn_pred", label: "ESPN", cls: "col-pred espn-col", sort: "espn_pred", expert: true },
];

const FLEX_POSITIONS = new Set(["RB", "WR", "TE"]);

// Match against all sources supplied by the view, including hidden columns.
// Ridge is the primary kicker forecast. A missing prediction never counts as zero.
export function filterPredictions(rows, filters, search, forecasts) {
    const { position, week, team, age, rookieOnly, minPts } = filters;
    const q = (search || "").trim().toLowerCase();
    const minimum = parseFloat(minPts);
    const bucket = AGE_BUCKETS.find((b) => b.value === age);
    return rows.filter((p) => {
        if (position === "FLEX") {
            if (!FLEX_POSITIONS.has(p.position)) return false;
        } else if (position !== "ALL" && p.position !== position) {
            return false;
        }
        if (week !== "ALL" && String(p.week) !== String(week)) return false;
        if (team !== "ALL" && p.team !== team) return false;
        if (!bucket.test(p.age)) return false;
        if (rookieOnly && p.is_rookie !== true) return false;
        if (q && !(p.name || "").toLowerCase().includes(q)) return false;
        return Number.isNaN(minimum) || forecasts.some(({ key }) => p[key] != null && p[key] >= minimum);
    });
}

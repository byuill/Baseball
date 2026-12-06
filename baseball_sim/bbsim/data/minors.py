"""Minor-league statistics (MLB Stats API) translated to MLB-equivalent lines.

Why: players with little or no MLB history (rookies, call-ups, prospects) would otherwise be rated almost
entirely from the regression prior. Their Triple-A ... Single-A records carry real information once they are
translated for (a) the offensive environment of the specific minor league they played in (the Pacific Coast
League and the International League are very different) and (b) the talent gap between that level and MLB.

Method (a standard "major-league equivalent", MLE):

    translated_rate = MLB_league_rate * (player_rate / his_minor_league_rate) * level_gap[stat]

applied to K, BB, HBP and HR per PA, BABIP, and the double/triple share of non-HR hits. ``level_gap`` is how
an *average* hitter at that level performs in MLB relative to an average MLB hitter (Triple-A is roughly
replacement level). Pitchers use the reciprocal factors. Translated lines are down-weighted by level
(``LEVEL_WEIGHT``: an MLE PA predicts less than an MLB PA) and by the same season weights as MLB stats.

The factors are deliberately simple, published-style approximations; they are constants here so they can be
tuned.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional

from .. import paths
from .http import cached_json, DownloadError

MLB = "https://statsapi.mlb.com/api/v1"
LEVELS = {11: "AAA", 12: "AA", 13: "A+", 14: "A"}

# Average hitter at the level, relative to an average MLB hitter (multipliers on the MLB league rate).
LEVEL_GAP = {
    "AAA": {"K": 1.13, "BB": 0.89, "HBP": 1.0, "HR": 0.72, "BABIP": 0.96, "X2B": 0.94, "X3B": 0.90},
    "AA": {"K": 1.22, "BB": 0.84, "HBP": 1.0, "HR": 0.60, "BABIP": 0.94, "X2B": 0.91, "X3B": 0.85},
    "A+": {"K": 1.32, "BB": 0.79, "HBP": 1.0, "HR": 0.50, "BABIP": 0.92, "X2B": 0.88, "X3B": 0.80},
    "A": {"K": 1.42, "BB": 0.74, "HBP": 1.0, "HR": 0.42, "BABIP": 0.90, "X2B": 0.85, "X3B": 0.75},
}
# How much one translated PA/BF counts relative to an MLB one.
LEVEL_WEIGHT = {"AAA": 0.80, "AA": 0.60, "A+": 0.45, "A": 0.35}

BAT_KEYS_IN = {"PA": "plateAppearances", "AB": "atBats", "H": "hits", "2B": "doubles", "3B": "triples",
               "HR": "homeRuns", "BB": "baseOnBalls", "IBB": "intentionalWalks", "HBP": "hitByPitch",
               "K": "strikeOuts", "SF": "sacFlies", "SH": "sacBunts", "SB": "stolenBases", "CS": "caughtStealing",
               "GIDP": "groundIntoDoublePlay", "G": "gamesPlayed"}
PIT_KEYS_IN = {"BF": "battersFaced", "AB": "atBats", "H": "hits", "2B": "doubles", "3B": "triples",
               "HR": "homeRuns", "BB": "baseOnBalls", "IBB": "intentionalWalks", "HBP": "hitBatsmen",
               "K": "strikeOuts", "SF": "sacFlies", "SH": "sacBunts", "G": "gamesPitched", "GS": "gamesStarted",
               "OUTS": "outs", "NP": "numberOfPitches", "WP": "wildPitches", "BK": "balks"}

Log = Optional[Callable[[str], None]]


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def minor_stats(group: str, season: int, sport_id: int, refresh=False, log: Log = None) -> list:
    """Season stats of every player at one minor-league level (cached)."""
    d = cached_json(f"{MLB}/stats", paths.raw_dir(season) / f"milb_{group}_{sport_id}.json",
                    {"stats": "season", "group": group, "season": season, "sportIds": sport_id,
                     "playerPool": "all", "limit": 8000}, refresh, log)
    return d["stats"][0]["splits"] if d.get("stats") else []


def download_minors(seasons: list, refresh=False, log: Log = print) -> list:
    errors = []
    for s in seasons:
        for sid, lev in LEVELS.items():
            for group in ("hitting", "pitching"):
                try:
                    rows = minor_stats(group, s, sid, refresh, log)
                    if log:
                        log(f"   {lev} {group} {s}: {len(rows)} records")
                except DownloadError as e:
                    errors.append(str(e))
                    if log:
                        log(f"   FAILED {lev} {group} {s}: {e}")
    return errors


def _rates(c: dict, n_key: str) -> dict:
    n = c.get(n_key, 0)
    nh = c.get("H", 0) - c.get("HR", 0)
    bip = c.get("AB", 0) - c.get("K", 0) - c.get("HR", 0) + c.get("SF", 0)
    return {"K": c.get("K", 0) / n if n else 0, "BB": c.get("BB", 0) / n if n else 0,
            "HBP": c.get("HBP", 0) / n if n else 0, "HR": c.get("HR", 0) / n if n else 0,
            "BABIP": nh / bip if bip > 0 else 0, "X2B": c.get("2B", 0) / nh if nh > 0 else 0,
            "X3B": c.get("3B", 0) / nh if nh > 0 else 0}


def _mlb_rates(lgd: dict) -> dict:
    pa = lgd.get("pa", {})
    return {"K": pa.get("K", 0.22), "BB": pa.get("BB", 0.085), "HBP": pa.get("HBP", 0.011),
            "HR": pa.get("HR", 0.03), "BABIP": lgd.get("babip", 0.29), "X2B": lgd.get("x2b", 0.2),
            "X3B": lgd.get("x3b", 0.02)}


def translate(c: dict, level: str, lg_rates: dict, mlb: dict, pitcher: bool, weight: float) -> dict:
    """Translate one minor-league line (counts) into MLB-equivalent counts, scaled by ``weight``."""
    n_key = "BF" if pitcher else "PA"
    n = c.get(n_key, 0)
    if n <= 0:
        return {}
    gap = LEVEL_GAP[level]
    pr = _rates(c, n_key)
    t = {}
    for e in ("K", "BB", "HBP", "HR", "BABIP", "X2B", "X3B"):
        base = lg_rates.get(e) or mlb[e]
        g = 1.0 / gap[e] if pitcher else gap[e]
        rel = pr[e] / base if base > 0 else 1.0
        t[e] = mlb[e] * rel * g
    t["K"] = min(t["K"], 0.6)
    t["BB"] = min(t["BB"], 0.3)
    t["HR"] = min(t["HR"], 0.12)
    t["BABIP"] = min(max(t["BABIP"], 0.18), 0.42)
    k, bb, hbp, hr = (t[e] * n for e in ("K", "BB", "HBP", "HR"))
    sh = c.get("SH", 0)
    sf = c.get("SF", 0)
    ab = max(n - bb - hbp - sf - sh, 0.0)
    bip = max(ab - k - hr + sf, 0.0)
    nh = t["BABIP"] * bip
    d2, d3 = nh * t["X2B"], nh * t["X3B"]
    out = {n_key: n, "AB": ab, "H": nh + hr, "1B": nh - d2 - d3, "2B": d2, "3B": d3, "HR": hr, "BB": bb,
           "HBP": hbp, "K": k, "SF": sf, "SH": sh, "IBB": 0.0}
    if pitcher:
        for key in ("G", "GS", "OUTS", "NP", "WP", "BK"):
            out[key] = c.get(key, 0)
    else:
        out["SB"] = c.get("SB", 0) * 0.9
        out["CS"] = c.get("CS", 0)
        out["GIDP"] = c.get("GIDP", 0)
        out["G"] = c.get("G", 0)
    return {key: v * weight for key, v in out.items()}


def attach_minors(lg, seasons_weights: dict, log: Log = print, download: bool = False, refresh: bool = False):
    """Translate cached minor-league stats and attach them to every player in ``lg``.

    seasons_weights: {season: weight} (the league's Marcel weights, most recent = 1).
    Sets ``p.mle_bat`` / ``p.mle_pit`` (weighted MLB-equivalent counts) and ``p.mle_info`` (raw PA/BF by level
    and season). Returns the number of players with any minor-league data.
    """
    log = log or (lambda m: None)
    mlb = _mlb_rates(lg.lg)
    for p in lg.players.values():
        p.mle_bat, p.mle_pit, p.mle_info = {}, {}, {}
    touched = set()
    for season, sw in sorted(seasons_weights.items()):
        for sid, lev in LEVELS.items():
            for group, keys, pitcher in (("hitting", BAT_KEYS_IN, False), ("pitching", PIT_KEYS_IN, True)):
                path = paths.raw_dir(season) / f"milb_{group}_{sid}.json"
                if not path.exists() and not download:
                    continue
                try:
                    rows = minor_stats(group, season, sid, refresh, log)
                except DownloadError as e:
                    log(f"  {lev} {group} {season} unavailable: {e}")
                    continue
                # league environments (per individual minor league, e.g. PCL vs International League)
                env = defaultdict(lambda: defaultdict(float))
                lines = []
                for r in rows:
                    st = r.get("stat", {})
                    c = {k: _num(st.get(src)) for k, src in keys.items()}
                    lid = (r.get("league") or {}).get("id")
                    for k, v in c.items():
                        env[lid][k] += v
                    lines.append((r["player"]["id"], lid, c))
                env_rates = {lid: _rates(e, "BF" if pitcher else "PA") for lid, e in env.items()}
                for pid, lid, c in lines:
                    p = lg.players.get(pid)
                    if p is None:
                        continue
                    t = translate(c, lev, env_rates[lid], mlb, pitcher, sw * LEVEL_WEIGHT[lev])
                    if not t:
                        continue
                    store = p.mle_pit if pitcher else p.mle_bat
                    for k, v in t.items():
                        store[k] = store.get(k, 0.0) + v
                    info = p.mle_info.setdefault("pit" if pitcher else "bat", {})
                    tag = f"{lev} {season}"
                    info[tag] = info.get(tag, 0.0) + c.get("BF" if pitcher else "PA", 0)
                    touched.add(pid)
    for pid in touched:
        p = lg.players[pid]
        p.mle_bat = {k: round(v, 2) for k, v in p.mle_bat.items()}
        p.mle_pit = {k: round(v, 2) for k, v in p.mle_pit.items()}
    lg.meta["minors"] = {"seasons": sorted(seasons_weights), "players": len(touched)}
    log(f"Minor-league translations attached to {len(touched)} players.")
    return len(touched)


def minors_available(season: int) -> bool:
    return all((paths.raw_dir(season) / f"milb_{g}_{sid}.json").exists() for sid in LEVELS
               for g in ("hitting", "pitching"))

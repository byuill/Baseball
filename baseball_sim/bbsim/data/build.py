"""Turn cached raw downloads into a :class:`~bbsim.model.league.League`.

Multi-season data are combined Marcel-style: counting stats from each season
are multiplied by a season weight (most recent = 1.0) and summed, so the
regression step in the engine sees an *effective* sample size.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Callable, Optional

from . import sources
from .. import paths
from ..model.constants import DEFAULT_LEAGUE, BAT_KEYS, PIT_KEYS
from ..model.league import League
from ..model.park import Park, PF_KEYS, neutral_factors
from ..model.player import Player
from ..model.team import Team

Log = Optional[Callable[[str], None]]

BAT_MAP = {"G": "gamesPlayed", "PA": "plateAppearances", "AB": "atBats", "H": "hits", "2B": "doubles",
           "3B": "triples", "HR": "homeRuns", "BB": "baseOnBalls", "IBB": "intentionalWalks",
           "HBP": "hitByPitch", "K": "strikeOuts", "SF": "sacFlies", "SH": "sacBunts",
           "GIDP": "groundIntoDoublePlay", "SB": "stolenBases", "CS": "caughtStealing", "R": "runs",
           "RBI": "rbi"}
PIT_MAP = {"G": "gamesPitched", "GS": "gamesStarted", "BF": "battersFaced", "OUTS": "outs", "AB": "atBats",
           "H": "hits", "2B": "doubles", "3B": "triples", "HR": "homeRuns", "BB": "baseOnBalls",
           "IBB": "intentionalWalks", "HBP": "hitBatsmen", "K": "strikeOuts", "R": "runs",
           "ER": "earnedRuns", "W": "wins", "L": "losses", "SV": "saves", "HLD": "holds",
           "BS": "blownSaves", "SVO": "saveOpportunities", "NP": "numberOfPitches", "WP": "wildPitches",
           "BK": "balks", "SB": "stolenBases", "CS": "caughtStealing", "GIDP": "groundIntoDoublePlay",
           "GF": "gamesFinished", "SF": "sacFlies", "SH": "sacBunts"}

DIV_SHORT = {"American League East": "AL East", "American League Central": "AL Central",
             "American League West": "AL West", "National League East": "NL East",
             "National League Central": "NL Central", "National League West": "NL West"}


def _num(v, default=0.0) -> float:
    if v is None or v == "":
        return default
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace("%", "")
    if s in ("", "-", ".---", "-.--", "null", "None"):
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _ip_to_outs(ip) -> float:
    s = str(ip or "0")
    if "." in s:
        a, b = s.split(".", 1)
        return int(a or 0) * 3 + int(b[:1] or 0)
    return int(_num(s)) * 3


def _counts(stat: dict, mapping: dict, w: float) -> dict:
    out = {}
    for k, src in mapping.items():
        v = stat.get(src)
        if v is None and k == "HBP":
            v = stat.get("hitByPitch")
        if v is None and k == "G":
            v = stat.get("gamesPlayed")
        if v is None and k == "OUTS":
            v = stat.get("outsPitched")
            if v is None and stat.get("inningsPitched") is not None:
                v = _ip_to_outs(stat.get("inningsPitched"))
        if v is None and k == "BF" and stat.get("plateAppearances") is not None:
            v = stat.get("plateAppearances")
        out[k] = _num(v) * w
    out["1B"] = out.get("H", 0) - out.get("2B", 0) - out.get("3B", 0) - out.get("HR", 0)
    if "PA" in mapping and not out.get("PA"):
        out["PA"] = out["AB"] + out["BB"] + out["HBP"] + out["SF"] + out["SH"]
    return out


def _add(acc: dict, c: dict):
    for k, v in c.items():
        acc[k] = acc.get(k, 0.0) + v


def _season_weights(stats_seasons: list, weights: Optional[list]) -> dict:
    stats_seasons = sorted(stats_seasons, reverse=True)
    if not weights:
        weights = [5, 4, 3, 2, 1][:len(stats_seasons)]
    mx = max(weights[:len(stats_seasons)])
    return {s: weights[i] / mx for i, s in enumerate(stats_seasons)}


def build_league(season: int, stats_seasons: list, weights: Optional[list] = None,
                 schedule_season: Optional[int] = None, current_rosters: bool = True,
                 active_size: int = 26, log: Log = print, minors: bool = True) -> League:
    log = log or (lambda m: None)
    sw = _season_weights(stats_seasons, weights)
    latest = max(sw)
    lg = League(season=schedule_season or season,
                name=f"MLB {schedule_season or season} (rosters {'current' if current_rosters else season}, "
                     f"stats {'+'.join(map(str, sorted(sw, reverse=True)))})")
    lg.meta.update({"roster_season": season, "stats_seasons": sorted(sw, reverse=True),
                    "season_weights": {str(k): v for k, v in sw.items()},
                    "schedule_season": schedule_season, "current_rosters": current_rosters,
                    "source": "MLB Stats API + Baseball Savant"})

    # ------------------------------------------------------------------ teams
    team_rows = sources.teams(season)
    id2abbr = {}
    for t in team_rows:
        abbr = t["abbreviation"]
        id2abbr[t["id"]] = abbr
        lg.teams[abbr] = Team(id=t["id"], abbr=abbr, name=t.get("name", abbr),
                              league={"American League": "AL", "National League": "NL"}.get(
                                  t.get("league", {}).get("name", ""), ""),
                              division=DIV_SHORT.get(t.get("division", {}).get("name", ""),
                                                     t.get("division", {}).get("name", "")),
                              venue_id=t.get("venue", {}).get("id", 0))
    log(f"Teams: {len(lg.teams)}")

    # ------------------------------------------------------------------ bios
    bios = {}
    for s in sorted(sw):  # oldest first, newer overwrite
        try:
            for p in sources.players(s):
                bios[p["id"]] = p
        except Exception as e:  # pragma: no cover - network edge
            log(f"  bios {s} unavailable: {e}")

    # ------------------------------------------------------------------ rosters
    roster40, active = {}, {}
    for t in team_rows:
        abbr = t["abbreviation"]
        try:
            roster40[abbr] = sources.roster(t["id"], season, "40Man", current_rosters)
        except Exception as e:
            log(f"  40-man roster {abbr} unavailable: {e}")
            roster40[abbr] = []
        try:
            active[abbr] = sources.roster(t["id"], season, "active", current_rosters)
        except Exception:
            active[abbr] = []
    roster_ids = {r["person"]["id"] for lst in list(roster40.values()) + list(active.values()) for r in lst}
    missing = [i for i in roster_ids if i not in bios]
    if missing:
        log(f"Fetching bios for {len(missing)} rostered players without stats ...")
        for p in sources.people(missing, season):
            bios[p["id"]] = p

    # ------------------------------------------------------------------ stats
    bat = defaultdict(lambda: {"all": {}, "vL": {}, "vR": {}})
    pit = defaultdict(lambda: {"all": {}, "vL": {}, "vR": {}})
    stat_team = {}
    for s, w in sorted(sw.items()):
        for row in sources.season_stats("hitting", s):
            pid = row["player"]["id"]
            _add(bat[pid]["all"], _counts(row["stat"], BAT_MAP, w))
            if s == latest:
                stat_team[pid] = row.get("team", {}).get("id")
            bios.setdefault(pid, {"id": pid, "fullName": row["player"]["fullName"]})
        for row in sources.season_stats("pitching", s):
            pid = row["player"]["id"]
            _add(pit[pid]["all"], _counts(row["stat"], PIT_MAP, w))
            if s == latest:
                stat_team.setdefault(pid, row.get("team", {}).get("id"))
            bios.setdefault(pid, {"id": pid, "fullName": row["player"]["fullName"]})
        for row in sources.split_stats("hitting", s):
            code = {"vl": "vL", "vr": "vR"}.get(row.get("split", {}).get("code"))
            if code:
                _add(bat[row["player"]["id"]][code], _counts(row["stat"], BAT_MAP, w))
        for row in sources.split_stats("pitching", s):
            code = {"vl": "vL", "vr": "vR"}.get(row.get("split", {}).get("code"))
            if code:
                _add(pit[row["player"]["id"]][code], _counts(row["stat"], PIT_MAP, w))
    log(f"Batting records: {len(bat)}, pitching records: {len(pit)}")

    # ------------------------------------------------------------------ fielding
    fld = defaultdict(dict)
    for s, w in sorted(sw.items()):
        for row in sources.season_stats("fielding", s):
            pos = row.get("position", {}).get("abbreviation")
            if pos not in ("P", "C", "1B", "2B", "3B", "SS", "LF", "CF", "RF"):
                continue
            st = row["stat"]
            f = fld[row["player"]["id"]].setdefault(pos, {})
            for k, src in (("ch", "chances"), ("e", "errors"), ("po", "putOuts"), ("a", "assists"),
                           ("dp", "doublePlays"), ("sb", "stolenBases"), ("cs", "caughtStealing"),
                           ("pb", "passedBall"), ("g", "games")):
                f[k] = f.get(k, 0.0) + _num(st.get(src)) * w
            f["inn"] = f.get("inn", 0.0) + _ip_to_outs(st.get("innings")) / 3.0 * w
        # Outs above average by position
        try:
            oaa = sources.savant_oaa(s)
        except Exception as e:
            log(f"  OAA {s} unavailable: {e}")
            oaa = {}
        for pos, rows in oaa.items():
            for r in rows:
                pid = int(_num(r.get("player_id")))
                f = fld[pid].setdefault(pos, {})
                wi = w * max(f.get("inn", 0.0), 1.0)
                f["_srd_w"] = f.get("_srd_w", 0.0) + wi
                f["_srd_s"] = f.get("_srd_s", 0.0) + wi * _num(r.get("diff_success_rate_formatted")) / 100.0
                f["oaa"] = f.get("oaa", 0.0) + _num(r.get("outs_above_average")) * w
                f["frp"] = f.get("frp", 0.0) + _num(r.get("fielding_runs_prevented")) * w
        try:
            for r in sources.savant_arm(s):
                pid = int(_num(r.get("player_id")))
                for pos in ("1B", "2B", "3B", "SS", "LF", "CF", "RF"):
                    a = _num(r.get(f"arm_{pos.lower()}"), None)
                    if a:
                        f = fld[pid].setdefault(pos, {})
                        f["_arm_w"] = f.get("_arm_w", 0.0) + w
                        f["_arm_s"] = f.get("_arm_s", 0.0) + w * a
        except Exception as e:
            log(f"  arm strength {s} unavailable: {e}")
        try:
            for r in sources.savant_poptime(s):
                pid = int(_num(r.get("entity_id")))
                pop = _num(r.get("pop_2b_sba"), None)
                if pop:
                    f = fld[pid].setdefault("C", {})
                    f["_pop_w"] = f.get("_pop_w", 0.0) + w
                    f["_pop_s"] = f.get("_pop_s", 0.0) + w * pop
        except Exception as e:
            log(f"  pop time {s} unavailable: {e}")
    for pid, poss in fld.items():
        for pos, f in poss.items():
            if f.get("_srd_w"):
                f["srd"] = f.pop("_srd_s") / f.pop("_srd_w")
            if f.get("_arm_w"):
                f["arm"] = f.pop("_arm_s") / f.pop("_arm_w")
            if f.get("_pop_w"):
                f["pop"] = f.pop("_pop_s") / f.pop("_pop_w")
            for k in [k for k in f if k.startswith("_")]:
                f.pop(k)

    # ------------------------------------------------------------------ statcast profiles
    sc_bat, sc_pit, speed = {}, {}, {}

    def merge_profile(store, rows, w):
        for r in rows:
            pid = int(_num(r.get("player_id")))
            pa = _num(r.get("pa"))
            if pa <= 0:
                continue
            kk, bbp = _num(r.get("k_percent")) / 100, _num(r.get("bb_percent")) / 100
            n = max(pa * (1 - kk - bbp - 0.011), 0.0)
            if n <= 0:
                continue
            vals = {
                "gb": _num(r.get("groundballs_percent")) / 100, "ld": _num(r.get("linedrives_percent")) / 100,
                "fb": _num(r.get("flyballs_percent")) / 100, "pu": _num(r.get("popups_percent")) / 100,
                "pull": _num(r.get("pull_percent")) / 100, "cent": _num(r.get("straightaway_percent")) / 100,
                "oppo": _num(r.get("opposite_percent")) / 100, "hard": _num(r.get("hard_hit_percent")) / 100,
                "barrel": _num(r.get("barrel_batted_rate")) / 100, "ev": _num(r.get("exit_velocity_avg")),
                "xba": _num(r.get("xba")), "xwoba": _num(r.get("xwoba")),
            }
            if sum(vals[k] for k in ("gb", "ld", "fb", "pu")) <= 0:
                continue
            acc = store.setdefault(pid, {"n": 0.0})
            wn = n * w
            for k, v in vals.items():
                acc[k] = (acc.get(k, 0.0) * acc["n"] + v * wn) / (acc["n"] + wn)
            acc["n"] += wn

    for s, w in sorted(sw.items()):
        try:
            merge_profile(sc_bat, sources.savant_custom("batter", s), w)
            merge_profile(sc_pit, sources.savant_custom("pitcher", s), w)
        except Exception as e:
            log(f"  statcast {s} unavailable: {e}")
        try:
            for r in sources.savant_sprint(s):
                pid = int(_num(r.get("player_id")))
                sp = _num(r.get("sprint_speed"), None)
                if sp:
                    a = speed.setdefault(pid, [0.0, 0.0])
                    a[0] += sp * w
                    a[1] += w
        except Exception as e:
            log(f"  sprint speed {s} unavailable: {e}")

    # ------------------------------------------------------------------ players
    all_ids = set(bat) | set(pit) | roster_ids
    for pid in all_ids:
        b = bios.get(pid, {"fullName": str(pid)})
        pos = (b.get("primaryPosition") or {}).get("abbreviation", "")
        if not pos:
            pos = "P" if pid in pit and pit[pid]["all"].get("BF", 0) > bat[pid]["all"].get("PA", 0) else "DH"
        if pos in ("OF",):
            pos = "LF"
        p = Player(id=pid, name=b.get("fullName", str(pid)), pos=pos,
                   bats=(b.get("batSide") or {}).get("code", "R"),
                   throws=(b.get("pitchHand") or {}).get("code", "R"),
                   age=b.get("currentAge"),
                   orig_team=id2abbr.get(stat_team.get(pid)) if stat_team.get(pid) else None)
        if pid in bat and bat[pid]["all"].get("PA", 0) > 0:
            p.batting = {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in bat[pid].items()}
        if pid in pit and pit[pid]["all"].get("BF", 0) > 0:
            p.pitching = {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in pit[pid].items()}
        if pid in sc_bat:
            p.bb_bat = {k: round(v, 4) for k, v in sc_bat[pid].items()}
        if pid in sc_pit:
            p.bb_pit = {k: round(v, 4) for k, v in sc_pit[pid].items()}
        if pid in speed:
            p.speed = round(speed[pid][0] / speed[pid][1], 2)
        if pid in fld:
            p.fielding = {pos_: {k: round(v, 4) for k, v in f.items()} for pos_, f in fld[pid].items()}
        lg.players[pid] = p
    log(f"Players in database: {len(lg.players)}")

    # ------------------------------------------------------------------ team rosters
    for abbr, t in lg.teams.items():
        ids40 = [r["person"]["id"] for r in roster40.get(abbr, [])]
        ids_act = [r["person"]["id"] for r in active.get(abbr, [])]
        if ids_act and len(ids_act) <= active_size + 2:
            act = ids_act
        else:
            act = select_active(lg, ids40 or ids_act, active_size)
        t.roster = [i for i in act if i in lg.players]
        t.reserves = [i for i in ids40 if i not in t.roster and i in lg.players]

    # ------------------------------------------------------------------ parks
    build_parks(lg, team_rows, season, max(sw), log)

    # ------------------------------------------------------------------ schedule
    if schedule_season:
        try:
            lg.schedule = build_schedule(sources.schedule(schedule_season), id2abbr, lg)
            log(f"Schedule {schedule_season}: {len(lg.schedule)} games")
        except Exception as e:
            log(f"  schedule unavailable ({e}); a generated schedule will be used")

    # ------------------------------------------------------------------ league averages
    lg.lg = compute_league_averages(lg)
    log("League averages: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in lg.lg.items() if not isinstance(v, dict)}))

    # ------------------------------------------------------------------ minor leagues (MLEs)
    if minors:
        from .minors import attach_minors
        attach_minors(lg, sw, log=log)

    # ------------------------------------------------------------------ depth charts
    from ..model.depth import build_all_depth
    build_all_depth(lg)
    log("Depth charts built.")
    return lg


def select_active(lg: League, ids: list, size: int = 26) -> list:
    """Pick an active roster (13 hitters incl. 2 C, 13 pitchers incl. 5 SP) by playing time."""
    hitters, pitchers = [], []
    for i in ids:
        p = lg.players.get(i)
        if not p:
            continue
        (pitchers if p.pos == "P" else hitters).append(p)
        if p.pos == "TWP":
            pitchers.append(p)
    n_pit = size // 2
    n_hit = size - n_pit
    hitters.sort(key=lambda p: -p.pa)
    catchers = [p for p in hitters if p.pos == "C"][:2]
    chosen_h = catchers + [p for p in hitters if p not in catchers][: n_hit - len(catchers)]
    outs = lambda p: p.pitching.get("all", {}).get("OUTS", 0)  # noqa: E731
    gs = lambda p: p.pitching.get("all", {}).get("GS", 0)  # noqa: E731
    starters = sorted(pitchers, key=lambda p: -gs(p))[:5]
    rest = sorted([p for p in pitchers if p not in starters], key=lambda p: -outs(p))
    chosen_p = starters + rest[: n_pit - len(starters)]
    out = []
    for p in chosen_h + chosen_p:
        if p.id not in out:
            out.append(p.id)
    return out


def build_parks(lg: League, team_rows: list, season: int, pf_season: int, log: Log):
    vrows = {}
    try:
        for v in sources.venues([t["venue"]["id"] for t in team_rows if t.get("venue")], season):
            vrows[v["id"]] = v
    except Exception as e:
        log(f"  venues unavailable: {e}")
    pf = {}
    for side in ("All", "L", "R"):
        for rolling in (1, 3):  # 3-year overrides 1-year when present
            try:
                rows = sources.savant_park_factors(pf_season, "" if side == "All" else side, rolling)
            except Exception as e:
                log(f"  park factors {side}/{rolling} unavailable: {e}")
                rows = []
            for r in rows:
                vid = int(_num(r.get("venue_id")))
                f = {k: _num(r.get(f"index_{k}"), 100.0) for k in PF_KEYS}
                pf.setdefault(vid, {})[side] = f
                pf[vid].setdefault("_name", r.get("venue_name"))
                pf[vid]["_src"] = f"Savant {r.get('year_range', pf_season)}"
    abbr_by_venue = {t["venue"]["id"]: t["abbreviation"] for t in team_rows if t.get("venue")}
    for vid, abbr in abbr_by_venue.items():
        v = vrows.get(vid, {})
        fi = v.get("fieldInfo", {})
        loc = v.get("location", {})
        facs = pf.get(vid, {})
        park = Park(id=vid, name=v.get("name") or facs.get("_name") or f"{abbr} park", team=abbr,
                    city=loc.get("city", ""),
                    factors={side: facs.get(side, neutral_factors()) for side in ("All", "L", "R")},
                    dims={k: fi.get(k) for k in ("leftLine", "leftCenter", "center", "rightCenter", "rightLine")
                          if fi.get(k)},
                    roof=fi.get("roofType", "Open"), turf=fi.get("turfType", "Grass"),
                    elevation=loc.get("elevation"), capacity=fi.get("capacity"),
                    source=facs.get("_src", "neutral (no park factor data)"))
        lg.parks[vid] = park
    log(f"Parks: {len(lg.parks) - 1} (park factors for {sum(1 for v in abbr_by_venue if v in pf)})")


def build_schedule(games: list, id2abbr: dict, lg: League) -> list:
    seen, out = set(), []
    for g in games:
        if g.get("gameType") != "R":
            continue
        st = (g.get("status") or {}).get("detailedState", "")
        if st in ("Postponed", "Cancelled", "Suspended") and (g.get("rescheduleDate") or g.get("rescheduleGameDate")):
            continue
        if st == "Cancelled":
            continue
        pk = g.get("gamePk")
        if pk in seen:
            continue
        seen.add(pk)
        away = id2abbr.get(g["teams"]["away"]["team"]["id"])
        home = id2abbr.get(g["teams"]["home"]["team"]["id"])
        if not away or not home:
            continue
        vid = (g.get("venue") or {}).get("id")
        if vid not in lg.parks:
            vid = lg.teams[home].venue_id
        out.append({"date": g.get("officialDate") or g.get("gameDate", "")[:10], "away": away, "home": home,
                    "park": vid, "pk": pk})
    out.sort(key=lambda r: (r["date"], r["pk"]))
    return out


def compute_league_averages(lg: League) -> dict:
    """League reference rates used by the matchup model (log5 baseline, priors)."""
    d = json.loads(json.dumps(DEFAULT_LEAGUE))
    tot = defaultdict(float)
    for p in lg.players.values():
        for k, v in p.batting.get("all", {}).items():
            tot[k] += v
    pa = tot["PA"]
    if pa > 1000:
        d["pa"] = {"K": tot["K"] / pa, "BB": tot["BB"] / pa, "HBP": tot["HBP"] / pa, "HR": tot["HR"] / pa}
        bip = tot["AB"] - tot["K"] - tot["HR"] + tot["SF"]
        d["babip"] = (tot["H"] - tot["HR"]) / bip
        nh = tot["H"] - tot["HR"]
        d["x2b"] = tot["2B"] / nh
        d["x3b"] = tot["3B"] / nh
        d["sb_att_opp"] = (tot["SB"] + tot["CS"]) / max(tot["1B"] + tot["BB"] + tot["HBP"], 1)
        d["sb_succ"] = tot["SB"] / max(tot["SB"] + tot["CS"], 1)
        d["gidp_pa"] = tot["GIDP"] / pa
        d["runs_pa"] = tot["R"] / pa
        d["sf_pa"] = tot["SF"] / pa
    # Platoon table from batter splits ------------------------------------------------
    plat = defaultdict(lambda: defaultdict(float))
    for p in lg.players.values():
        for split, phand in (("vL", "L"), ("vR", "R")):
            c = p.batting.get(split)
            if not c:
                continue
            bh = p.bats if p.bats in ("L", "R") else ("R" if phand == "L" else "L")
            for k, v in c.items():
                plat[bh + phand][k] += v
    table = {}
    for key, c in plat.items():
        pa_ = c.get("PA", 0)
        if pa_ < 500:
            continue
        bip = c["AB"] - c["K"] - c["HR"] + c["SF"]
        table[key] = {"PA": pa_, "K": c["K"] / pa_, "BB": c["BB"] / pa_, "HBP": c["HBP"] / pa_,
                      "HR": c["HR"] / pa_, "BABIP": (c["H"] - c["HR"]) / bip if bip else d["babip"]}
    d["platoon"] = table
    # Pitching league totals --------------------------------------------------------
    pt = defaultdict(float)
    starts = defaultdict(float)
    for p in lg.players.values():
        c = p.pitching.get("all", {})
        for k, v in c.items():
            pt[k] += v
        if c.get("GS", 0) >= 5 and c.get("GS", 0) >= 0.8 * c.get("G", 1):
            starts["NP"] += c.get("NP", 0)
            starts["GS"] += c.get("GS", 0)
            starts["BF"] += c.get("BF", 0)
    if pt["BF"] > 1000:
        d["np_pa"] = pt["NP"] / pt["BF"] if pt["NP"] else d["np_pa"]
        d["wp_pa"] = (pt["WP"] + pt["BK"]) / pt["BF"]
        d["era"] = 9 * pt["ER"] / (pt["OUTS"] / 3) if pt["OUTS"] else 4.2
        d["ra9"] = 9 * pt["R"] / (pt["OUTS"] / 3) if pt["OUTS"] else 4.5
        d["fip_const"] = d["era"] - (13 * pt["HR"] + 3 * (pt["BB"] + pt["HBP"]) - 2 * pt["K"]) / (pt["OUTS"] / 3)
    if starts["GS"]:
        d["np_start"] = starts["NP"] / starts["GS"]
        d["bf_start"] = starts["BF"] / starts["GS"]
    # Statcast profile averages (weighted by batted balls) ---------------------------
    acc = defaultdict(float)
    n = 0.0
    for p in lg.players.values():
        b = p.bb_bat
        if b and b.get("n", 0) > 0:
            for k in ("gb", "ld", "fb", "pu", "pull", "cent", "oppo", "hard", "barrel"):
                acc[k] += b.get(k, 0) * b["n"]
            n += b["n"]
    if n > 1000:
        tsum = acc["gb"] + acc["ld"] + acc["fb"] + acc["pu"]
        d["types"] = {"GB": acc["gb"] / tsum, "LD": acc["ld"] / tsum, "FB": acc["fb"] / tsum, "PU": acc["pu"] / tsum}
        ssum = acc["pull"] + acc["cent"] + acc["oppo"]
        d["spray"] = {"pull": acc["pull"] / ssum, "cent": acc["cent"] / ssum, "oppo": acc["oppo"] / ssum}
        d["hard"] = acc["hard"] / n
        d["barrel"] = acc["barrel"] / n
    sp = [p.speed for p in lg.players.values() if p.speed and p.pa >= 100]
    if sp:
        d["speed"] = sum(sp) / len(sp)
    # Fielding reference by position --------------------------------------------------
    fpos = defaultdict(lambda: defaultdict(float))
    arms = defaultdict(list)
    for p in lg.players.values():
        for pos, f in p.fielding.items():
            fpos[pos]["ch"] += f.get("ch", 0)
            fpos[pos]["e"] += f.get("e", 0)
            fpos[pos]["inn"] += f.get("inn", 0)
            fpos[pos]["sb"] += f.get("sb", 0)
            fpos[pos]["cs"] += f.get("cs", 0)
            fpos[pos]["pb"] += f.get("pb", 0)
            if f.get("arm") and f.get("inn", 0) > 50:
                arms[pos].append(f["arm"])
    d["err_rate"] = {pos: (v["e"] / v["ch"] if v["ch"] else 0.015) for pos, v in fpos.items()}
    d["arm"] = {pos: sum(v) / len(v) for pos, v in arms.items() if v}
    c = fpos.get("C")
    if c and c["sb"] + c["cs"] > 0:
        d["c_cs_rate"] = c["cs"] / (c["sb"] + c["cs"])
        d["pb_inn"] = c["pb"] / max(c["inn"], 1)
    pops = [p.fielding["C"]["pop"] for p in lg.players.values() if "C" in p.fielding and p.fielding["C"].get("pop")]
    if pops:
        d["pop"] = sum(pops) / len(pops)
    d["games"] = tot.get("G", 0)
    return d

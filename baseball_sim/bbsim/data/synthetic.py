"""Synthetic players and leagues.

A synthetic player is described by *rates* (K%, BB%, HR%, BABIP, batted-ball mix,
spray, speed, defense ...) plus a "sample size" (PA or BF). The rates are turned
into consistent counting stats, so the engine treats the player exactly like a
real one - including regression: a 100-PA synthetic player is pulled toward
the league prior much more than a 2000-PA one.
"""
from __future__ import annotations

import random
from typing import Optional

from ..model.constants import DEFAULT_LEAGUE
from ..model.league import League
from ..model.park import Park
from ..model.player import Player
from ..model.team import Team

BATTER_FIELDS = {  # key: (label, default, min, max, step)
    "K%": ("Strikeout rate", 0.222, 0.03, 0.45, 0.005),
    "BB%": ("Walk rate", 0.085, 0.01, 0.25, 0.005),
    "HBP%": ("HBP rate", 0.011, 0.0, 0.05, 0.001),
    "HR%": ("HR per PA", 0.030, 0.0, 0.12, 0.001),
    "BABIP": ("BABIP", 0.290, 0.18, 0.40, 0.005),
    "2B share": ("Doubles share of non-HR hits", 0.22, 0.05, 0.45, 0.01),
    "3B share": ("Triples share of non-HR hits", 0.019, 0.0, 0.08, 0.002),
    "GB%": ("Ground ball %", 0.43, 0.2, 0.7, 0.01),
    "LD%": ("Line drive %", 0.24, 0.1, 0.35, 0.01),
    "FB%": ("Fly ball %", 0.26, 0.1, 0.5, 0.01),
    "PU%": ("Popup %", 0.07, 0.0, 0.2, 0.01),
    "Pull%": ("Pull %", 0.39, 0.2, 0.6, 0.01),
    "Cent%": ("Center %", 0.36, 0.2, 0.5, 0.01),
    "Oppo%": ("Opposite field %", 0.25, 0.1, 0.45, 0.01),
    "Hard%": ("Hard-hit % (95+ mph)", 0.39, 0.15, 0.65, 0.01),
    "Speed": ("Sprint speed (ft/s)", 27.0, 22.0, 31.0, 0.1),
    "SB att": ("Steal attempts per time on 1B", 0.10, 0.0, 0.6, 0.01),
    "SB succ": ("Steal success rate", 0.78, 0.4, 0.97, 0.01),
}
PITCHER_FIELDS = {
    "K%": ("Strikeout rate", 0.222, 0.08, 0.45, 0.005),
    "BB%": ("Walk rate", 0.085, 0.02, 0.2, 0.005),
    "HBP%": ("HBP rate", 0.011, 0.0, 0.04, 0.001),
    "HR%": ("HR per batter faced", 0.030, 0.005, 0.07, 0.001),
    "BABIP": ("BABIP allowed", 0.290, 0.22, 0.36, 0.005),
    "GB%": ("Ground ball %", 0.43, 0.25, 0.65, 0.01),
    "LD%": ("Line drive %", 0.24, 0.15, 0.3, 0.01),
    "FB%": ("Fly ball %", 0.26, 0.15, 0.45, 0.01),
    "PU%": ("Popup %", 0.07, 0.02, 0.15, 0.01),
    "Hard%": ("Hard-hit % allowed", 0.39, 0.25, 0.5, 0.01),
    "Pitches/PA": ("Pitches per batter", 3.9, 3.4, 4.4, 0.05),
    "Stamina": ("Pitches per start (SP) / outing", 90.0, 15.0, 115.0, 1.0),
}

BATTER_ARCHETYPES = {
    "League average": {},
    "Elite slugger": {"K%": 0.25, "BB%": 0.14, "HR%": 0.065, "BABIP": 0.305, "FB%": 0.34, "GB%": 0.35,
                      "Hard%": 0.56, "Pull%": 0.44, "Speed": 26.8, "SB att": 0.05},
    "Contact / speed": {"K%": 0.13, "BB%": 0.07, "HR%": 0.012, "BABIP": 0.325, "GB%": 0.50, "FB%": 0.20,
                        "Hard%": 0.30, "Speed": 29.8, "SB att": 0.35, "SB succ": 0.85, "3B share": 0.045},
    "Three true outcomes": {"K%": 0.33, "BB%": 0.15, "HR%": 0.055, "BABIP": 0.28, "FB%": 0.38, "GB%": 0.32,
                            "Hard%": 0.50, "Pull%": 0.47, "Speed": 26.0, "SB att": 0.02},
    "Glove-first shortstop": {"K%": 0.20, "BB%": 0.065, "HR%": 0.015, "BABIP": 0.285, "Hard%": 0.31,
                              "Speed": 28.5, "SB att": 0.14},
    "Replacement level": {"K%": 0.26, "BB%": 0.07, "HR%": 0.02, "BABIP": 0.278, "Hard%": 0.33},
}
PITCHER_ARCHETYPES = {
    "League average starter": {"Stamina": 90.0},
    "Ace starter": {"K%": 0.31, "BB%": 0.06, "HR%": 0.022, "BABIP": 0.278, "Hard%": 0.34, "Stamina": 100.0},
    "Ground-ball starter": {"K%": 0.19, "BB%": 0.07, "HR%": 0.020, "GB%": 0.56, "FB%": 0.18, "Stamina": 92.0},
    "Elite closer": {"K%": 0.36, "BB%": 0.075, "HR%": 0.018, "BABIP": 0.27, "Hard%": 0.33, "Stamina": 22.0,
                     "Pitches/PA": 4.0},
    "Middle reliever": {"K%": 0.24, "BB%": 0.09, "HR%": 0.028, "Stamina": 25.0},
    "Replacement reliever": {"K%": 0.19, "BB%": 0.105, "HR%": 0.036, "BABIP": 0.30, "Stamina": 25.0},
}


def defaults(fields: dict) -> dict:
    return {k: v[1] for k, v in fields.items()}


def _platoon_split(rates: dict, lg: dict, bh: str, vs: str) -> dict:
    """Scale K/BB/HBP/HR rates by the league platoon effect for (bh vs vs)."""
    plat = lg.get("platoon") or {}
    key = bh + vs
    out = dict(rates)
    if key in plat:
        tot = {e: sum(plat.get(bh + h, {}).get(e, 0) * plat.get(bh + h, {}).get("PA", 0) for h in "LR") /
               max(sum(plat.get(bh + h, {}).get("PA", 0) for h in "LR"), 1) for e in ("K", "BB", "HBP", "HR")}
        for e in ("K", "BB", "HBP", "HR"):
            if tot[e]:
                out[e + "%"] = rates[e + "%"] * plat[key][e] / tot[e]
    return out


def _bat_counts(r: dict, pa: float) -> dict:
    k, bb, hbp, hr = (r["K%"] * pa, r["BB%"] * pa, r["HBP%"] * pa, r["HR%"] * pa)
    sf = 0.007 * pa
    ab = pa - bb - hbp - sf
    bip = ab - k - hr + sf
    hits = r["BABIP"] * bip
    d2, d3 = r["2B share"] * hits, r["3B share"] * hits
    s1 = hits - d2 - d3
    return {"G": round(pa / 4.2, 1), "PA": pa, "AB": ab, "H": hits + hr, "1B": s1, "2B": d2, "3B": d3, "HR": hr,
            "BB": bb, "IBB": 0.0, "HBP": hbp, "K": k, "SF": sf, "SH": 0.0,
            "GIDP": 0.017 * pa, "R": 0.12 * pa, "RBI": 0.115 * pa}


def make_batter(pid: int, name: str, rates: dict, pa: float = 600.0, bats: str = "R", throws: str = "R",
                positions: Optional[dict] = None, lg: Optional[dict] = None) -> Player:
    """positions: {"SS": {"srd": 0.02, "arm": 85.0}, ...}  (srd = success-rate differential)."""
    lg = lg or DEFAULT_LEAGUE
    r = defaults(BATTER_FIELDS)
    r.update(rates)
    allc = _bat_counts(r, pa)
    opps = allc["1B"] + allc["BB"] + allc["HBP"]
    att = r["SB att"] * opps
    allc["SB"], allc["CS"] = att * r["SB succ"], att * (1 - r["SB succ"])
    share_l = 0.28
    batting = {"all": allc}
    for vs, sh in (("L", share_l), ("R", 1 - share_l)):
        bh = bats if bats in "LR" else ("R" if vs == "L" else "L")
        batting["v" + vs] = _bat_counts(_platoon_split(r, lg, bh, vs), pa * sh)
    tsum = r["GB%"] + r["LD%"] + r["FB%"] + r["PU%"]
    ssum = r["Pull%"] + r["Cent%"] + r["Oppo%"]
    n = allc["AB"] - allc["K"] + allc["SF"]
    bb = {"n": n, "gb": r["GB%"] / tsum, "ld": r["LD%"] / tsum, "fb": r["FB%"] / tsum, "pu": r["PU%"] / tsum,
          "pull": r["Pull%"] / ssum, "cent": r["Cent%"] / ssum, "oppo": r["Oppo%"] / ssum, "hard": r["Hard%"],
          "barrel": max(r["Hard%"] - 0.31, 0.01)}
    positions = positions or {}
    fielding = {}
    inn = pa / 4.3 * 8.7
    for pos, f in positions.items():
        ch = inn / 9 * {"C": 7.5, "1B": 8.5, "2B": 4.8, "3B": 2.6, "SS": 4.3, "LF": 2.0, "CF": 2.6, "RF": 2.1}.get(pos, 3)
        err_rate = (lg.get("err_rate") or {}).get(pos, 0.015)
        fielding[pos] = {"inn": inn, "ch": ch, "e": ch * err_rate * f.get("err_mult", 1.0), "srd": f.get("srd", 0.0)}
        if f.get("arm"):
            fielding[pos]["arm"] = f["arm"]
        if pos == "C":
            fielding[pos].update({"sb": 60.0, "cs": 15.0, "pb": inn * 0.0055})
    primary = next(iter(positions), "DH")
    return Player(id=pid, name=name, pos=primary, bats=bats, throws=throws, synthetic=True, batting=batting,
                  bb_bat=bb, speed=r["Speed"], fielding=fielding,
                  notes="synthetic batter: " + ", ".join(f"{k}={v:.3g}" for k, v in rates.items()))


def _pit_counts(r: dict, bf: float, starter: bool) -> dict:
    k, bb, hbp, hr = r["K%"] * bf, r["BB%"] * bf, r["HBP%"] * bf, r["HR%"] * bf
    sf = 0.007 * bf
    ab = bf - bb - hbp - sf
    bip = ab - k - hr + sf
    hits = r["BABIP"] * bip
    outs = ab - hits - hr + sf + 0.017 * bf  # + double plays
    np_ = r["Pitches/PA"] * bf
    if starter:
        gs = np_ / max(r["Stamina"], 30)
        g = gs
    else:
        g = np_ / max(r["Stamina"] * 0.62, 10)
        gs = 0.0
    ra = (hits + hr + bb + hbp) * 0.38 + hr * 0.6
    return {"G": g, "GS": gs, "BF": bf, "OUTS": outs, "AB": ab, "H": hits + hr, "1B": hits * 0.78,
            "2B": hits * 0.2, "3B": hits * 0.02, "HR": hr, "BB": bb, "IBB": 0.0, "HBP": hbp, "K": k,
            "R": ra, "ER": ra * 0.92, "NP": np_, "WP": 0.0085 * bf, "BK": 0.0, "SF": sf, "SH": 0.0,
            "W": 0.0, "L": 0.0, "SV": 0.0 if starter else g * 0.05, "HLD": 0.0, "BS": 0.0, "SVO": 0.0,
            "SB": 0.0, "CS": 0.0, "GIDP": 0.017 * bf, "GF": 0.0}


def make_pitcher(pid: int, name: str, rates: dict, bf: float = 700.0, throws: str = "R", starter: bool = True,
                 lg: Optional[dict] = None, bats: str = "R") -> Player:
    lg = lg or DEFAULT_LEAGUE
    r = defaults(PITCHER_FIELDS)
    r.update(rates)
    allc = _pit_counts(r, bf, starter)
    pitching = {"all": allc}
    for vs, sh in (("L", 0.42), ("R", 0.58)):
        pitching["v" + vs] = _pit_counts(_platoon_split(r, lg, vs, throws), bf * sh, starter)
    tsum = r["GB%"] + r["LD%"] + r["FB%"] + r["PU%"]
    n = allc["AB"] - allc["K"] + allc["SF"]
    bb = {"n": n, "gb": r["GB%"] / tsum, "ld": r["LD%"] / tsum, "fb": r["FB%"] / tsum, "pu": r["PU%"] / tsum,
          "pull": 0.39, "cent": 0.36, "oppo": 0.25, "hard": r["Hard%"]}
    return Player(id=pid, name=name, pos="P", bats=bats, throws=throws, synthetic=True, pitching=pitching,
                  bb_pit=bb, fielding={"P": {"inn": allc["OUTS"] / 3, "ch": bf * 0.05, "e": bf * 0.0012}},
                  notes="synthetic pitcher: " + ", ".join(f"{k}={v:.3g}" for k, v in rates.items()))


def batter_rates(p: Player) -> dict:
    """Observed (un-regressed) rates of an existing player, for editing/cloning."""
    r = defaults(BATTER_FIELDS)
    c = p.batting.get("all") or {}
    pa = c.get("PA", 0)
    if pa > 0:
        r.update({"K%": c.get("K", 0) / pa, "BB%": c.get("BB", 0) / pa, "HBP%": c.get("HBP", 0) / pa,
                  "HR%": c.get("HR", 0) / pa})
        bip = c.get("AB", 0) - c.get("K", 0) - c.get("HR", 0) + c.get("SF", 0)
        h = c.get("H", 0) - c.get("HR", 0)
        if bip > 0:
            r["BABIP"] = h / bip
        if h > 0:
            r["2B share"], r["3B share"] = c.get("2B", 0) / h, c.get("3B", 0) / h
        opps = c.get("1B", 0) + c.get("BB", 0) + c.get("HBP", 0)
        att = c.get("SB", 0) + c.get("CS", 0)
        if opps > 0:
            r["SB att"] = att / opps
        if att > 0:
            r["SB succ"] = c.get("SB", 0) / att
    b = p.bb_bat
    if b and b.get("n"):
        r.update({"GB%": b.get("gb", r["GB%"]), "LD%": b.get("ld", r["LD%"]), "FB%": b.get("fb", r["FB%"]),
                  "PU%": b.get("pu", r["PU%"]), "Pull%": b.get("pull", r["Pull%"]),
                  "Cent%": b.get("cent", r["Cent%"]), "Oppo%": b.get("oppo", r["Oppo%"]),
                  "Hard%": b.get("hard", r["Hard%"])})
    if p.speed:
        r["Speed"] = p.speed
    return r


def pitcher_rates(p: Player) -> dict:
    r = defaults(PITCHER_FIELDS)
    c = p.pitching.get("all") or {}
    bf = c.get("BF", 0)
    if bf > 0:
        r.update({"K%": c.get("K", 0) / bf, "BB%": c.get("BB", 0) / bf, "HBP%": c.get("HBP", 0) / bf,
                  "HR%": c.get("HR", 0) / bf})
        bip = c.get("AB", 0) - c.get("K", 0) - c.get("HR", 0) + c.get("SF", 0)
        if bip > 0:
            r["BABIP"] = (c.get("H", 0) - c.get("HR", 0)) / bip
        if c.get("NP"):
            r["Pitches/PA"] = c["NP"] / bf
            g, gs = c.get("G", 0), c.get("GS", 0)
            if gs > 0:
                r["Stamina"] = max((c["NP"] - (g - gs) * 17) / gs, 30)
            elif g > 0:
                r["Stamina"] = c["NP"] / g * 1.6
    b = p.bb_pit
    if b and b.get("n"):
        r.update({"GB%": b.get("gb", r["GB%"]), "LD%": b.get("ld", r["LD%"]), "FB%": b.get("fb", r["FB%"]),
                  "PU%": b.get("pu", r["PU%"]), "Hard%": b.get("hard", r["Hard%"])})
    return r


# --------------------------------------------------------------------------- synthetic league
DIVS = [("AL", "AL East"), ("AL", "AL Central"), ("AL", "AL West"), ("NL", "NL East"), ("NL", "NL Central"),
        ("NL", "NL West")]
FIRST = ["Alex", "Ben", "Carlos", "Derek", "Eli", "Frank", "Gabe", "Hector", "Ivan", "Jose", "Kyle", "Luis",
         "Mason", "Nate", "Omar", "Pete", "Ramon", "Sam", "Tyler", "Victor", "Will", "Yuki", "Zach"]
LAST = ["Adams", "Baker", "Cruz", "Diaz", "Evans", "Flores", "Garcia", "Hill", "Ito", "Jones", "Kim", "Lopez",
        "Miller", "Nunez", "Ortiz", "Perez", "Reyes", "Smith", "Torres", "Upton", "Vega", "White", "Young"]


def synthetic_league(n_teams: int = 30, seed: int = 1, talent_sd: float = 0.12) -> League:
    """A fully fictional league (for offline use, demos and tests)."""
    from ..model.depth import build_all_depth
    rng = random.Random(seed)
    lg = League(season=2027, name=f"Synthetic league ({n_teams} teams)")
    lg.meta["source"] = "synthetic"
    pid = 1

    def nm():
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}"

    def jitter(base: dict, keys_up=(), keys_down=()):
        z = rng.gauss(0, 1)
        out = {}
        for k in keys_up:
            out[k] = base[k] * (1 + talent_sd * z + rng.gauss(0, talent_sd / 2))
        for k in keys_down:
            out[k] = base[k] * (1 - talent_sd * z + rng.gauss(0, talent_sd / 2))
        return out

    bdef, pdef = defaults(BATTER_FIELDS), defaults(PITCHER_FIELDS)
    for i in range(n_teams):
        league_, div = DIVS[i % len(DIVS)] if n_teams >= 6 else ("AL", "AL East")
        abbr = f"T{i + 1:02d}"
        vid = 9000 + i
        hr_pf = rng.uniform(85, 118)
        lg.parks[vid] = Park(id=vid, name=f"{abbr} Field", team=abbr, source="synthetic",
                             factors={s: {"hr": hr_pf, "1b": 100.0, "2b": rng.uniform(92, 110),
                                          "3b": rng.uniform(70, 140), "so": rng.uniform(96, 104),
                                          "bb": 100.0, "bacon": rng.uniform(96, 105), "hits": 100.0,
                                          "runs": 100.0} for s in ("All", "L", "R")})
        t = Team(id=1000 + i, abbr=abbr, name=f"Synthetic {abbr}", league=league_, division=div, venue_id=vid)
        for pos in ("C", "C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "SS", "CF", "1B", "LF"):
            r = jitter(bdef, ("BB%", "HR%", "BABIP", "Hard%"), ("K%",))
            r["Speed"] = rng.gauss(27.0 - (1.5 if pos == "C" else 0), 1.0)
            r["BABIP"] = min(max(r["BABIP"], 0.24), 0.34)
            srd = rng.gauss(0, 0.015)
            bats = rng.choice("RRRLLS")
            p = make_batter(pid, nm(), r, pa=rng.uniform(250, 1500), bats=bats, throws="R",
                            positions={pos: {"srd": srd, "arm": rng.gauss(85, 4)}}, lg=lg.lg)
            p.orig_team = abbr
            lg.players[pid] = p
            t.roster.append(pid)
            pid += 1
        for k in range(13):
            starter = k < 5
            r = jitter(pdef, ("K%",), ("BB%", "HR%"))
            r["Stamina"] = rng.gauss(92, 6) if starter else rng.gauss(24, 4)
            p = make_pitcher(pid, nm(), r, bf=rng.uniform(150, 2000) if starter else rng.uniform(80, 600),
                             throws=rng.choice("RRRL"), starter=starter, lg=lg.lg)
            p.orig_team = abbr
            if k == 5:
                p.pitching["all"]["SV"] = 30.0
            lg.players[pid] = p
            t.roster.append(pid)
            pid += 1
        lg.teams[abbr] = t
    build_all_depth(lg)
    return lg

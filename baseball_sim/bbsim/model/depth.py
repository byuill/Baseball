"""Automatic depth charts: lineups vs RHP/LHP, rotation, closer, setup, bullpen.

Uses a quick, settings-independent valuation (regressed wOBA + fielding
success-rate differential) so it can run right after a roster change.
"""
from __future__ import annotations

from .constants import WOBA_W, OUT_OF_POS_PENALTY
from .league import League
from .player import Player
from .team import Team

POS_ORDER = ("C", "SS", "CF", "2B", "3B", "RF", "LF", "1B")
# Approximate balls in play handled per full season at each position (for runs value of defense)
POS_CHANCES = {"C": 60, "1B": 250, "2B": 420, "3B": 330, "SS": 450, "LF": 280, "CF": 380, "RF": 290}
RUNS_PER_OUT = 0.8
SIMILAR = {"SS": ("2B", "3B"), "2B": ("SS", "3B"), "3B": ("SS", "2B", "1B"), "1B": ("3B", "LF", "RF"),
           "LF": ("RF", "CF"), "RF": ("LF", "CF"), "CF": ("LF", "RF"), "C": ()}


def woba(c: dict, lg: dict, reg_pa: float = 220.0, platoon_key: str = None) -> float:
    """Regressed wOBA from counting stats."""
    lgw = league_woba(lg)
    if not c or not c.get("PA"):
        return lgw - 0.025
    num = (WOBA_W["BB"] * (c.get("BB", 0) - c.get("IBB", 0)) + WOBA_W["HBP"] * c.get("HBP", 0) +
           WOBA_W["1B"] * c.get("1B", 0) + WOBA_W["2B"] * c.get("2B", 0) + WOBA_W["3B"] * c.get("3B", 0) +
           WOBA_W["HR"] * c.get("HR", 0))
    den = c.get("PA", 0) - c.get("IBB", 0) - c.get("SH", 0)
    if den <= 0:
        return lgw - 0.025
    return (num + reg_pa * lgw) / (den + reg_pa)


def league_woba(lg: dict) -> float:
    pa = lg.get("pa", {})
    babip = lg.get("babip", 0.29)
    bip = 1 - pa.get("K", .22) - pa.get("BB", .083) - pa.get("HBP", .011) - pa.get("HR", .03)
    hits = bip * babip
    x2, x3 = lg.get("x2b", .2), lg.get("x3b", .017)
    return (WOBA_W["BB"] * pa.get("BB", .083) + WOBA_W["HBP"] * pa.get("HBP", .011) + WOBA_W["HR"] * pa.get("HR", .03)
            + hits * ((1 - x2 - x3) * WOBA_W["1B"] + x2 * WOBA_W["2B"] + x3 * WOBA_W["3B"]))


def _eff(counts: dict, mle: dict) -> dict:
    """MLB counts plus translated minor-league counts."""
    c = dict(counts or {})
    for k, v in (mle or {}).items():
        c[k] = c.get(k, 0.0) + v
    return c


def _proj_w(n: float) -> float:
    """Depth-chart weight of an imported projection given n PA/BF of history."""
    return 1.0 - 0.5 * min(n / 600.0, 1.0)


def batter_value(p: Player, lg: dict, vs: str = None) -> float:
    """Offensive runs per 600 PA above league average (optionally vs a pitcher hand)."""
    c = _eff(p.batting.get("all", {}), p.mle_bat)
    base = woba(c, lg)
    pb = (p.proj or {}).get("bat")
    if pb and pb.get("PA", 0) > 0:
        w = _proj_w(c.get("PA", 0))
        base = w * woba(pb, lg, reg_pa=0.0) + (1 - w) * base
    if vs:
        split = p.batting.get("v" + vs, {})
        if split.get("PA", 0) > 0:
            # regress split to overall with 500 PA
            s_pa = split["PA"]
            s = woba(split, lg, reg_pa=0.0)
            base = (s * s_pa + base * 500) / (s_pa + 500)
        else:
            bh = p.bats if p.bats in "LR" else ("R" if vs == "L" else "L")
            base += 0.012 if bh != vs else -0.012
    return (base - league_woba(lg)) / 1.2 * 600


# Depth-chart penalty (runs/season) for playing someone with no experience at a position.
# Deliberately large: managers essentially never do this.
NO_EXPERIENCE_RUNS = {"C": -60, "SS": -30, "CF": -30, "2B": -20, "3B": -20, "LF": -12, "RF": -12, "1B": -8}


def fielding_value(p: Player, pos: str) -> float:
    """Defensive runs per season at a position (strongly negative if inexperienced)."""
    if pos == "DH":
        return 0.0
    f = p.fielding.get(pos)
    inn = f.get("inn", 0) if f else 0
    if inn < 20:
        if pos == p.pos:   # his listed primary position (e.g. a rookie's minor-league position): unknown, not unfit
            return -4.0
        sim = [q for q in SIMILAR.get(pos, ()) if p.fielding.get(q, {}).get("inn", 0) >= 100]
        return NO_EXPERIENCE_RUNS.get(pos, -15) * (0.5 if sim else 1.0)
    srd = f.get("srd", 0.0) * inn / (inn + 600.0)
    # small preference for players who actually play the position regularly
    familiarity = -6.0 * 150.0 / (inn + 150.0)
    return srd * POS_CHANCES.get(pos, 300) * RUNS_PER_OUT + familiarity


def pitcher_value(p: Player, lg: dict) -> float:
    """Runs saved per 200 BF vs league average from a regressed FIP-style rate."""
    c = _eff(p.pitching.get("all", {}), p.mle_pit)
    lp = lg.get("pa", {})
    bf = c.get("BF", 0)
    q = (p.proj or {}).get("pit")
    if bf <= 0 and not (q and q.get("BF")):
        return -6.0
    k = (c.get("K", 0) + 70 * lp.get("K", .22)) / (bf + 70)
    bb = (c.get("BB", 0) + c.get("HBP", 0) + 170 * (lp.get("BB", .083) + lp.get("HBP", .011))) / (bf + 170)
    hr = (c.get("HR", 0) + 700 * lp.get("HR", .03)) / (bf + 700)
    if q and q.get("BF", 0) > 0:
        w, qb = _proj_w(bf), q["BF"]
        k = w * q.get("K", 0) / qb + (1 - w) * k
        bb = w * (q.get("BB", 0) + q.get("HBP", 0.009 * qb)) / qb + (1 - w) * bb
        hr = w * q.get("HR", 0) / qb + (1 - w) * hr
    lg_val = 13 * lp.get("HR", .03) + 3 * (lp.get("BB", .083) + lp.get("HBP", .011)) - 2 * lp.get("K", .22)
    val = 13 * hr + 3 * bb - 2 * k
    return (lg_val - val) * 200 / 3.0 * 0.9


def is_starter(p: Player) -> bool:
    c = _eff(p.pitching.get("all", {}), p.mle_pit)
    g, gs = c.get("G", 0), c.get("GS", 0)
    q = (p.proj or {}).get("pit")
    if g < 3 and q and q.get("G"):
        g, gs = q["G"], q.get("GS", 0)
    return gs >= 3 and gs >= 0.4 * max(g, 1)


def optimal_assignment(hitters: list, off: dict) -> dict:
    """Exact best assignment of hitters to the 8 fielding positions + DH.

    Dynamic programme over players x bitmask of filled positions (2^9 states).
    """
    positions = list(POS_ORDER) + ["DH"]
    npos = len(positions)
    full = (1 << npos) - 1
    val = [[off[p.id] + fielding_value(p, pos) for pos in positions] for p in hitters]
    NEG = -1e18
    dp = {0: (0.0, ())}
    for i in range(len(hitters)):
        nxt = dict(dp)
        for mask, (v, picks) in dp.items():
            for j in range(npos):
                if not mask & (1 << j):
                    nm = mask | (1 << j)
                    nv = v + val[i][j]
                    if nv > nxt.get(nm, (NEG,))[0]:
                        nxt[nm] = (nv, picks + ((i, j),))
        dp = nxt
    best_mask = full if full in dp else max(dp, key=lambda m: (bin(m).count("1"), dp[m][0]))
    return {positions[j]: hitters[i].id for i, j in dp[best_mask][1]}


def build_lineup(team: Team, lg: League, vs: str) -> list:
    hitters = [lg.players[i] for i in team.roster if i in lg.players and lg.players[i].pos != "P"]
    if len(hitters) < 9:  # pad with any non-pitchers on the 40-man
        extra = [lg.players[i] for i in team.reserves if i in lg.players and lg.players[i].pos != "P"]
        extra.sort(key=lambda p: -p.pa)
        hitters += extra[: 9 - len(hitters)]
    if len(hitters) < 9:  # last resort: pitchers bat
        extra = [lg.players[i] for i in team.roster if i in lg.players and lg.players[i] not in hitters]
        hitters += extra[: 9 - len(hitters)]
    off = {p.id: batter_value(p, lg.lg, vs) for p in hitters}
    assign = optimal_assignment(hitters, off)
    nine = sorted(assign.items(), key=lambda kv: -off[kv[1]])
    # "The Book" ordering: best hitters in slots 2 and 4, then 1, 5, 3, then the rest
    slot_order = [1, 3, 0, 4, 2, 5, 6, 7, 8]
    order = [None] * len(nine)
    for rank, (pos, pid) in enumerate(nine):
        order[slot_order[rank] if rank < len(slot_order) else rank] = [pid, pos]
    return [e for e in order if e]


def build_staff(team: Team, lg: League):
    pitchers = [lg.players[i] for i in team.roster if i in lg.players and lg.players[i].pos in ("P", "TWP")]
    if len(pitchers) < 6:
        extra = [lg.players[i] for i in team.reserves if i in lg.players and lg.players[i].pos in ("P", "TWP")]
        extra.sort(key=lambda p: -p.bf)
        pitchers += extra[: 8 - len(pitchers)]
    val = {p.id: pitcher_value(p, lg.lg) for p in pitchers}
    sps = sorted([p for p in pitchers if is_starter(p)], key=lambda p: -val[p.id])
    rotation = sps[:5]
    if len(rotation) < 5:
        others = sorted([p for p in pitchers if p not in rotation],
                        key=lambda p: -(p.pitching.get("all", {}).get("OUTS", 0) / max(p.pitching.get("all", {}).get("G", 1), 1)
                                        + val[p.id]))
        rotation += others[: 5 - len(rotation)]
    pen = [p for p in pitchers if p not in rotation]
    sv = lambda p: p.pitching.get("all", {}).get("SV", 0)  # noqa: E731
    hld = lambda p: p.pitching.get("all", {}).get("HLD", 0)  # noqa: E731
    closer = None
    if pen:
        top_sv = max(pen, key=sv)
        closer = top_sv if sv(top_sv) >= 8 else max(pen, key=lambda p: val[p.id])
    rest = [p for p in pen if p is not closer]
    setup = sorted(rest, key=lambda p: -(val[p.id] + 0.15 * hld(p)))[:2]
    bullpen = sorted(rest, key=lambda p: -val[p.id])
    team.rotation = [p.id for p in rotation]
    team.closer = closer.id if closer else None
    team.setup = [p.id for p in setup]
    team.bullpen = [p.id for p in bullpen]


def build_depth(team: Team, lg: League):
    team.lineup_R = build_lineup(team, lg, "R")
    team.lineup_L = build_lineup(team, lg, "L")
    build_staff(team, lg)
    team.custom_depth = False


def build_all_depth(lg: League, only_auto: bool = False):
    for t in lg.teams.values():
        if only_auto and t.custom_depth:
            continue
        build_depth(t, lg)


def validate_team(team: Team, lg: League) -> list:
    """Return a list of human-readable problems with a team's depth chart."""
    problems = []
    for hand, lu in (("R", team.lineup_R), ("L", team.lineup_L)):
        if len(lu) != 9:
            problems.append(f"Lineup vs {hand}HP has {len(lu)} batters (needs 9)")
        poss = [e[1] for e in lu]
        for pos in ("C", "1B", "2B", "3B", "SS", "LF", "CF", "RF"):
            if pos not in poss:
                problems.append(f"Lineup vs {hand}HP has no {pos}")
        ids = [e[0] for e in lu]
        if len(set(ids)) != len(ids):
            problems.append(f"Lineup vs {hand}HP lists a player twice")
        for pid in ids:
            if pid not in team.roster:
                problems.append(f"{lg.players[pid].name if pid in lg.players else pid} (vs {hand}HP) is not on the active roster")
    if not team.rotation:
        problems.append("No starting rotation")
    if not team.bullpen and team.closer is None:
        problems.append("Empty bullpen")
    return problems

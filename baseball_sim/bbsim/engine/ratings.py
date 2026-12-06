"""Derive simulation ratings (true-talent estimates) from raw player counts.

For every rate the estimate is a Bayesian-style shrinkage

    rate = (observed_count + k * m * prior) / (opportunities + k * m)

where ``k`` is the stat's stabilisation point (constants.REG_BAT / REG_PIT) and
``m`` the user's regression scale. With ``talent_sampling`` enabled the rate is
instead *drawn* from the matching Beta posterior, giving each simulated
replicate a plausible "true talent" (parameter uncertainty).
"""
from __future__ import annotations

import math
import random
from typing import Optional

from ..model.constants import (REG_BAT, REG_PIT, REG_ERR_CH, OUT_OF_POS_PENALTY, DEFAULT_LEAGUE)
from ..model.league import League
from ..data.projections import projected_rates_bat, projected_rates_pit
from ..data.fangraphs_advanced import discipline_prior
from ..model.player import Player
from .settings import SimSettings

STAT4 = ("K", "BB", "HBP", "HR")
SIMILAR = {"SS": ("2B", "3B"), "2B": ("SS", "3B"), "3B": ("SS", "2B", "1B"), "1B": ("3B", "LF", "RF"),
           "LF": ("RF", "CF"), "RF": ("LF", "CF"), "CF": ("LF", "RF"), "C": (), "P": ()}

# Replacement-level multipliers relative to league average
REPL_BAT = {"K": 1.12, "BB": 0.88, "HBP": 1.0, "HR": 0.72, "BABIP": 0.96, "X2B": 0.92, "X3B": 0.9}
REPL_PIT = {"K": 0.86, "BB": 1.12, "HBP": 1.05, "HR": 1.15, "BABIP": 1.02, "X2B": 1.0, "X3B": 1.0}
BLEND_PA = 300.0  # playing time at which the blended prior is halfway to league average

# share of home runs that are fly balls / line drives (for removing HR from batted-ball mix)
HR_FB_SHARE, HR_LD_SHARE, HR_HARD_SHARE = 0.78, 0.21, 0.98


def odds_adjust(p, log_multiplier):
    """Bounded binary odds shift, preserving the [0,1] support."""
    p = min(max(p, 1e-9), 1-1e-9)
    odds = p / (1-p) * math.exp(min(max(log_multiplier, -20), 20))
    return odds / (1+odds)


def center_split_k(rates, target, weights):
    """Preserve the pooled pitcher K skill while retaining platoon odds ratios."""
    total = sum(weights.values())
    if total <= 0:
        return rates
    target = min(max(target, 1e-5), .75)
    lo, hi = -12., 12.
    for _ in range(35):
        mid = (lo + hi)/2
        avg = sum(weights[h]*odds_adjust(rates[h][0], mid) for h in rates)/total
        if avg < target:
            lo = mid
        else:
            hi = mid
    out = {}
    for h,v in rates.items():
        k = odds_adjust(v[0], (lo+hi)/2)
        scale = (1-k)/max(1-v[0], 1e-9)
        out[h] = [k] + [x*scale for x in v[1:]]
    return out


def flyball_hr_prior(profile, counts, league_pa, league_fb, park_div=1.):
    """HR/PA from fly-ball exposure and regressed HR conversion.

    Statcast FB includes HR fly balls, unlike the engine's non-HR profile.
    Use the same approximate HR fly-ball share in player and league terms.
    Return None if the required exposure/profile is unavailable.
    """
    n = float(counts.get("BF", 0) or 0)
    bbe = n - sum(counts.get(k, 0) for k in ("K", "BB", "HBP"))
    sample = float(profile.get("n", 0) or 0)
    fb = float(profile.get("fb", 0) or 0)
    if n <= 0 or bbe <= 0 or sample <= 0 or not 0 < fb <= 1 or not 0 < league_fb <= 1:
        return None
    league_bbe = 1-sum(league_pa[:3])
    if league_bbe <= 0:
        return None
    lg_fb = league_bbe*league_fb
    # Regress fly-ball share using profile exposure, not BF.
    f = (sample*fb+80*league_fb)/(sample+80)
    exposure = bbe*f
    league_conversion = min(.6, HR_FB_SHARE*league_pa[3]/lg_fb)
    observed = HR_FB_SHARE*counts.get("HR",0)/max(park_div,1e-6)
    conversion = (min(max(observed,0),exposure)+200*league_conversion)/(exposure+200)
    return min(.2, max(.001, exposure/n*conversion/HR_FB_SHARE))


class BatR:
    __slots__ = ("pid", "name", "bats", "pa", "babip", "x2", "x3", "types", "hard", "spray", "speed",
                 "sb_att", "sb_succ", "pos")


class PitR:
    __slots__ = ("pid", "name", "throws", "pa", "babip", "types", "hard", "spray", "np_pa", "stamina",
                 "wp", "is_sp")


class Ratings:
    """Lazily computed, cached ratings for every player in a league under given settings."""

    def __init__(self, league: League, settings: SimSettings, seed: Optional[int] = None):
        self.league = league
        self.s = settings
        self.lg = dict(DEFAULT_LEAGUE)
        self.lg.update(league.lg or {})
        self.rng = random.Random(seed) if settings.talent_sampling else None
        self._bat, self._pit, self._fld, self._c = {}, {}, {}, {}
        self._setup_league()

    # ---------------------------------------------------------------- league refs
    def _setup_league(self):
        lg = self.lg
        pa = lg["pa"]
        base = [pa["K"], pa["BB"], pa["HBP"], pa["HR"]]
        self.lg_pa_all = base + [1 - sum(base)]
        self.lg_babip_all = lg["babip"]
        plat = lg.get("platoon", {}) or {}
        self.lg_pa, self.lg_babip = {}, {}
        tot = {"L": 0.0, "R": 0.0}
        for bh in "LR":
            for ph in "LR":
                e = plat.get(bh + ph)
                if e:
                    v = [e["K"], e["BB"], e["HBP"], e["HR"]]
                    self.lg_pa[(bh, ph)] = v + [1 - sum(v)]
                    self.lg_babip[(bh, ph)] = e["BABIP"]
                    tot[ph] += e["PA"]
                else:
                    self.lg_pa[(bh, ph)] = list(self.lg_pa_all)
                    self.lg_babip[(bh, ph)] = self.lg_babip_all
        n = tot["L"] + tot["R"]
        self.share_lhp = tot["L"] / n if n else 0.28
        # league rates by batter hand (over pitcher hands) and by pitcher hand (over batter hands)
        self.lg_bh, self.lg_bh_babip = {}, {}
        for bh in "LRS":
            if bh == "S":
                a, b = self.lg_pa[("R", "L")], self.lg_pa[("L", "R")]
                ba, bb_ = self.lg_babip[("R", "L")], self.lg_babip[("L", "R")]
            else:
                a, b = self.lg_pa[(bh, "L")], self.lg_pa[(bh, "R")]
                ba, bb_ = self.lg_babip[(bh, "L")], self.lg_babip[(bh, "R")]
            w = self.share_lhp
            self.lg_bh[bh] = [w * x + (1 - w) * y for x, y in zip(a, b)]
            self.lg_bh_babip[bh] = w * ba + (1 - w) * bb_
        wl = self._lhb_share()
        self.lg_ph, self.lg_ph_babip = {}, {}
        for ph in "LR":
            a, b = self.lg_pa[("L", ph)], self.lg_pa[("R", ph)]
            self.lg_ph[ph] = [wl * x + (1 - wl) * y for x, y in zip(a, b)]
            self.lg_ph_babip[ph] = wl * self.lg_babip[("L", ph)] + (1 - wl) * self.lg_babip[("R", ph)]
        # batted-ball references (non-HR balls in play)
        hrs = pa["HR"] / max(pa["HR"] + self.lg_pa_all[4], 1e-6)
        self.lg_hr_share = hrs
        t = lg["types"]
        raw = [t["GB"], max(t["LD"] - HR_LD_SHARE * hrs, 0.01), max(t["FB"] - HR_FB_SHARE * hrs, 0.01), t["PU"]]
        s = sum(raw)
        self.lg_types = [x / s for x in raw]
        sp = lg["spray"]
        self.lg_spray = [sp["pull"], sp["cent"], sp["oppo"]]
        self.lg_hard = max(0.05, (lg["hard"] - HR_HARD_SHARE * hrs) / (1 - hrs))
        self.lg_speed = lg.get("speed", 27.0)
        self.lg_x2, self.lg_x3 = lg["x2b"], lg["x3b"]
        self.lg_np = lg.get("np_pa", 3.9)
        self.lg_np_start = lg.get("np_start", 90.0)
        self.lg_wp = lg.get("wp_pa", 0.008)
        self.lg_sb_att = lg.get("sb_att_opp", 0.10)
        self.lg_sb_succ = lg.get("sb_succ", 0.78)

    def _lhb_share(self) -> float:
        plat = self.lg.get("platoon", {}) or {}
        l = sum(plat.get("L" + ph, {}).get("PA", 0) for ph in "LR")
        r = sum(plat.get("R" + ph, {}).get("PA", 0) for ph in "LR")
        return l / (l + r) if l + r else 0.42

    # ---------------------------------------------------------------- helpers
    def _park_adj(self, p: Player) -> dict:
        """Divisors that remove half a season of home-park influence from a player's stats."""
        return self._park_adj_team(p.orig_team)

    def _park_adj_team(self, abbr) -> dict:
        if not self.s.neutralize_home_park or not abbr or abbr not in self.league.teams:
            return {}
        park = self.league.home_park(abbr)
        f = lambda k: 0.5 + 0.5 * park.factor(k)  # noqa: E731
        return {"K": f("so"), "BB": f("bb"), "HR": f("hr"), "HBP": 1.0, "BABIP": f("bacon"),
                "X2B": f("2b") / f("1b"), "X3B": f("3b") / f("1b")}

    def _with_mle(self, c: dict, mle: dict, adj: dict) -> dict:
        """MLB counts plus translated minor-league counts (MLE).

        MLE counts are already park/league neutral; they are multiplied by the player's home-park divisors here
        so that the neutralisation applied later to the combined line leaves them unchanged.
        """
        s = self.s
        if not mle or not s.use_minors or s.mle_weight <= 0:
            return c
        w = s.mle_weight
        a = lambda k: adj.get(k, 1.0)  # noqa: E731
        out = dict(c)
        for k, v in mle.items():
            if k == "H":
                continue
            mult = a(k) if k in ("K", "BB", "HBP", "HR") else a("X2B") if k == "2B" else a("X3B") if k == "3B" else 1.0
            out[k] = out.get(k, 0.0) + w * v * mult
        nh = mle.get("H", 0.0) - mle.get("HR", 0.0)
        out["H"] = c.get("H", 0.0) + w * (nh * a("BABIP") + mle.get("HR", 0.0) * a("HR"))
        return out

    def _proj_weight(self, has_proj: bool, n: float) -> float:
        """Weight of an imported projection vs the stats-based estimate (n = PA/BF of history)."""
        s = self.s
        if not has_proj or s.talent_source == "stats":
            return 0.0
        if s.talent_source == "projections":
            return 1.0
        return 1.0 - (1.0 - s.projection_weight) * min(n / 300.0, 1.0)

    def _proj_adj(self, p: Player) -> dict:
        return self._park_adj_team((p.proj or {}).get("team") or self.league.team_of(p.id))

    def _shrink(self, count: float, n: float, prior: float, k: float) -> float:
        km = k * self.s.regression_scale
        den = n + km
        if den <= 0:
            return prior
        mean = (count + km * prior) / den
        mean = min(max(mean, 1e-5), 0.999)
        if self.rng is not None:
            conc = max(den, 5.0)
            mean = self.rng.betavariate(max(mean * conc, 1e-3), max((1 - mean) * conc, 1e-3))
            mean = min(max(mean, 1e-5), 0.999)
        return mean

    def _prior(self, lg_val: float, repl_mult: float, n: float) -> float:
        tgt = self.s.regression_target
        repl = lg_val * repl_mult
        if tgt == "league":
            return lg_val
        if tgt == "replacement":
            return repl
        q = n / (n + BLEND_PA)
        return repl + q * (lg_val - repl)

    def _shrink_dist(self, vals: list, n: float, prior: list, ks: list) -> list:
        out = []
        for v, pr, k in zip(vals, prior, ks):
            km = k * self.s.regression_scale
            out.append((v * n + km * pr) / (n + km) if n + km > 0 else pr)
        s = sum(out)
        return [x / s for x in out]

    # ---------------------------------------------------------------- batters
    def bat(self, pid: int) -> BatR:
        r = self._bat.get(pid)
        if r is None:
            r = self._bat[pid] = self._make_bat(self.league.players[pid])
        return r

    def _make_bat(self, p: Player) -> BatR:
        s = self.s
        r = BatR()
        r.pid, r.name, r.bats, r.pos = p.id, p.name, (p.bats if p.bats in ("L", "R", "S") else "R"), p.pos
        adj = self._park_adj(p)
        c = self._with_mle(p.batting.get("all", {}) or {}, p.mle_bat, adj)
        n = float(c.get("PA", 0) or 0)
        lgh = self.lg_bh[r.bats]
        overall = {}
        for i, e in enumerate(STAT4):
            prior = self._prior(lgh[i], REPL_BAT[e], n)
            prior = discipline_prior(p, "bat", e, prior, adj.get(e, 1.0), s.fg_discipline_weight)
            overall[e] = self._shrink(c.get(e, 0) / adj.get(e, 1.0), n, prior, REG_BAT[e])
        bip = c.get("AB", 0) - c.get("K", 0) - c.get("HR", 0) + c.get("SF", 0)
        hits = c.get("H", 0) - c.get("HR", 0)
        babip = self._shrink(hits / adj.get("BABIP", 1.0), max(bip, 0), self._prior(self.lg_bh_babip[r.bats],
                             REPL_BAT["BABIP"], n), REG_BAT["BABIP"])
        pr = projected_rates_bat(p.proj) if p.proj else None
        wp = self._proj_weight(pr is not None, n)
        padj = self._proj_adj(p) if wp > 0 else {}
        mix = lambda cur, key, div=1.0: cur if (wp <= 0 or pr.get(key) is None) else \
            (1 - wp) * cur + wp * pr[key] / div  # noqa: E731
        for e in STAT4:
            overall[e] = mix(overall[e], e, padj.get(e, 1.0))
        babip = mix(babip, "BABIP", padj.get("BABIP", 1.0))
        # speed (needed for priors of triples and steals)
        if p.speed:
            r.speed = p.speed
        else:
            r.speed = self.lg_speed - {"C": 1.6, "1B": 1.0, "DH": 1.0, "P": 1.0}.get(p.pos, 0.3)
        sp_dev = r.speed - self.lg_speed
        nh = max(hits, 0)
        r.x2 = self._shrink(c.get("2B", 0) / adj.get("X2B", 1.0), nh,
                            self._prior(self.lg_x2, REPL_BAT["X2B"], n), REG_BAT["X2B"])
        x3_prior = self._prior(self.lg_x3, REPL_BAT["X3B"], n) * max(0.25, 1 + 0.35 * sp_dev)
        r.x3 = self._shrink(c.get("3B", 0) / adj.get("X3B", 1.0), nh, x3_prior, REG_BAT["X3B"])
        r.x2 = mix(r.x2, "X2B", padj.get("X2B", 1.0))
        r.x3 = mix(r.x3, "X3B", padj.get("X3B", 1.0))
        # platoon splits
        r.pa, r.babip = {}, {}
        for ph in "LR":
            bh_eff = r.bats if r.bats in "LR" else ("R" if ph == "L" else "L")
            vec, bab = [], babip
            split = p.batting.get("v" + ph) or {}
            ns = float(split.get("PA", 0) or 0)
            for i, e in enumerate(STAT4):
                base = overall[e]
                if s.platoon_mode in ("league", "observed"):
                    base *= self.lg_pa[(bh_eff, ph)][i] / max(lgh[i], 1e-6)
                    if s.platoon_mode == "observed" and ns > 0:
                        base = (split.get(e, 0) / adj.get(e, 1.0) + s.platoon_reg_pa * base) / (ns + s.platoon_reg_pa)
                vec.append(base)
            if s.platoon_mode in ("league", "observed"):
                bab = babip * self.lg_babip[(bh_eff, ph)] / max(self.lg_bh_babip[r.bats], 1e-6)
                if s.platoon_mode == "observed" and ns > 0:
                    sb = split.get("AB", 0) - split.get("K", 0) - split.get("HR", 0) + split.get("SF", 0)
                    sh = split.get("H", 0) - split.get("HR", 0)
                    if sb > 0:
                        k = s.platoon_reg_pa * 0.7
                        bab = (sh / adj.get("BABIP", 1.0) + k * bab) / (sb + k)
            tot = sum(vec)
            if tot > 0.8:
                vec = [v * 0.8 / tot for v in vec]
            r.pa[ph] = vec + [1 - sum(vec)]
            r.babip[ph] = min(max(bab, 0.15), 0.45)
        # batted-ball profile
        r.types, r.hard, r.spray = self._profile(p.bb_bat, c, REG_BAT)
        # base stealing
        opps = c.get("1B", 0) + c.get("BB", 0) + c.get("HBP", 0)
        att = c.get("SB", 0) + c.get("CS", 0)
        att_prior = self.lg_sb_att * max(0.15, 1 + 0.55 * sp_dev)
        k_sb = REG_BAT["SB"] * max(s.regression_scale, 0.05)
        r.sb_att = (att + k_sb * att_prior) / (opps + k_sb)
        succ_prior = min(max(self.lg_sb_succ + 0.03 * sp_dev, 0.4), 0.95)
        r.sb_succ = (c.get("SB", 0) + k_sb * succ_prior) / (att + k_sb)
        r.sb_att = mix(r.sb_att, "SB_ATT")
        r.sb_succ = mix(r.sb_succ, "SB_SUCC")
        return r

    def _profile(self, bb: dict, c: dict, REG: dict):
        """Non-HR batted-ball type mix, hard-hit rate and spray from a Statcast profile."""
        if not bb or not bb.get("n"):
            return list(self.lg_types), self.lg_hard, list(self.lg_spray)
        n = float(bb["n"])
        bbe = c.get("AB", 0) - c.get("K", 0) + c.get("SF", 0) if "AB" in c else c.get("BF", 0) - c.get("K", 0) - c.get("BB", 0) - c.get("HBP", 0)
        hrs = min(max(c.get("HR", 0) / bbe, 0.0), 0.25) if bbe > 0 else self.lg_hr_share
        raw = [bb.get("gb", 0), max(bb.get("ld", 0) - HR_LD_SHARE * hrs, 0.005),
               max(bb.get("fb", 0) - HR_FB_SHARE * hrs, 0.005), bb.get("pu", 0)]
        s = sum(raw) or 1.0
        raw = [x / s for x in raw]
        types = self._shrink_dist(raw, n, self.lg_types, [REG["GB"], REG["LD"], REG["FB"], REG["PU"]])
        hard_raw = min(max((bb.get("hard", self.lg_hard) - HR_HARD_SHARE * hrs) / max(1 - hrs, 0.5), 0.02), 0.9)
        km = REG["HARD"] * self.s.regression_scale
        hard = (hard_raw * n + km * self.lg_hard) / (n + km)
        spr = [bb.get("pull", 0), bb.get("cent", 0), bb.get("oppo", 0)]
        ss = sum(spr)
        if ss <= 0:
            spray = list(self.lg_spray)
        else:
            spray = self._shrink_dist([x / ss for x in spr], n, self.lg_spray, [REG["SPRAY"]] * 3)
        return types, hard, spray

    # ---------------------------------------------------------------- pitchers
    def pit(self, pid: int) -> PitR:
        r = self._pit.get(pid)
        if r is None:
            r = self._pit[pid] = self._make_pit(self.league.players[pid])
        return r

    def _make_pit(self, p: Player) -> PitR:
        s = self.s
        r = PitR()
        r.pid, r.name, r.throws = p.id, p.name, (p.throws if p.throws in ("L", "R") else "R")
        adj = self._park_adj(p)
        c = self._with_mle(p.pitching.get("all", {}) or {}, p.mle_pit, adj)
        n = float(c.get("BF", 0) or 0)
        lgp = self.lg_ph[r.throws]
        overall = {}
        for i, e in enumerate(STAT4):
            prior = self._prior(lgp[i], REPL_PIT[e], n)
            prior = discipline_prior(p, "pit", e, prior, adj.get(e, 1.0), s.fg_discipline_weight)
            if e == "HR" and s.pitcher_hrfb_weight > 0:
                fb_prior = flyball_hr_prior(p.bb_pit, c, self.lg_pa_all, self.lg["types"]["FB"], adj.get(e,1.0))
                if fb_prior is not None:
                    w = min(max(s.pitcher_hrfb_weight,0),1)
                    # Keep the fly-ball estimate as an alternative talent
                    # estimate, not additional HR observations.
                    prior = (1-w)*prior + w*fb_prior
            k = REG_PIT[e] * (max(0,s.pitcher_k_regression_scale) if e == "K" else 1)
            overall[e] = self._shrink(c.get(e, 0) / adj.get(e, 1.0), n, prior, k)
        bip = c.get("AB", 0) - c.get("K", 0) - c.get("HR", 0) + c.get("SF", 0)
        hits = c.get("H", 0) - c.get("HR", 0)
        babip = self._shrink(hits / adj.get("BABIP", 1.0), max(bip, 0),
                             self._prior(self.lg_ph_babip[r.throws], REPL_PIT["BABIP"], n), REG_PIT["BABIP"])
        pr = projected_rates_pit(p.proj) if p.proj else None
        wp = self._proj_weight(pr is not None, n)
        if wp > 0:
            padj = self._proj_adj(p)
            for e in STAT4:
                if pr.get(e) is not None:
                    overall[e] = (1 - wp) * overall[e] + wp * pr[e] / padj.get(e, 1.0)
            if pr.get("BABIP") is not None:
                babip = (1 - wp) * babip + wp * pr["BABIP"] / padj.get("BABIP", 1.0)
        r.pa, r.babip = {}, {}
        for bh in "LR":
            vec = []
            split = p.pitching.get("v" + bh) or {}
            ns = float(split.get("BF", 0) or 0)
            for i, e in enumerate(STAT4):
                base = overall[e]
                if s.platoon_mode in ("league", "observed"):
                    base *= self.lg_pa[(bh, r.throws)][i] / max(lgp[i], 1e-6)
                    if s.platoon_mode == "observed" and ns > 0:
                        base = (split.get(e, 0) / adj.get(e, 1.0) + s.platoon_reg_pa * base) / (ns + s.platoon_reg_pa)
                vec.append(base)
            bab = babip
            if s.platoon_mode in ("league", "observed"):
                bab = babip * self.lg_babip[(bh, r.throws)] / max(self.lg_ph_babip[r.throws], 1e-6)
                if s.platoon_mode == "observed" and ns > 0:
                    sb = split.get("AB", 0) - split.get("K", 0) - split.get("HR", 0) + split.get("SF", 0)
                    sh = split.get("H", 0) - split.get("HR", 0)
                    if sb > 0 and 0 <= sh <= sb:
                        # Pitcher BABIP is particularly noisy; use stronger regression.
                        k = max(s.platoon_reg_pa, REG_PIT["BABIP"] * s.regression_scale) * 0.7
                        bab = (sh / adj.get("BABIP", 1.0) + k * bab) / (sb + k)
            tot = sum(vec)
            if tot > 0.8:
                vec = [v * 0.8 / tot for v in vec]
            r.pa[bh] = vec + [1 - sum(vec)]
            r.babip[bh] = min(max(bab, 0.15), 0.45)
        if s.platoon_mode == "observed" and s.historical_exposure_calibration:
            weights = {h: float((p.pitching.get("v"+h) or {}).get("BF",0) or 0) for h in "LR"}
            r.pa = center_split_k(r.pa, overall["K"], weights)
        r.types, r.hard, r.spray = self._profile(p.bb_pit, c, REG_PIT)
        np_ = c.get("NP", 0)
        r.np_pa = (np_ + 200 * self.lg_np) / (n + 200) if np_ else self.lg_np
        g, gs = c.get("G", 0), c.get("GS", 0)
        if g < 3 and pr and pr.get("G"):   # no usable history: projected role (G/GS/IP)
            g, gs = pr["G"], pr.get("GS") or 0
            np_ = (pr.get("IP") or 0) * 16.0   # ~16 pitches per inning
        r.is_sp = gs >= 3 and gs >= 0.4 * max(g, 1)
        if gs >= 1 and np_:
            per_start = max((np_ - (g - gs) * 17.0) / gs, 30.0)
            r.stamina = (per_start * gs + 8 * self.lg_np_start) / (gs + 8) if r.is_sp else min(per_start, 75)
        elif g > 0 and np_:
            r.stamina = min(max(np_ / g * 1.8, 20.0), 50.0)
        else:
            r.stamina = 35.0 if p.pos == "P" else 15.0
        r.stamina = min(max(r.stamina, 15.0), 115.0)
        r.wp = (c.get("WP", 0) + c.get("BK", 0) + 500 * self.lg_wp) / (n + 500)
        return r

    # ---------------------------------------------------------------- fielding
    def fld(self, pid: int, pos: str):
        """(success-rate differential, error rate per chance, arm z-score)."""
        key = (pid, pos)
        v = self._fld.get(key)
        if v is None:
            v = self._fld[key] = self._make_fld(self.league.players.get(pid), pos)
        return v

    def _make_fld(self, p: Optional[Player], pos: str):
        lg_err = (self.lg.get("err_rate") or {}).get(pos, 0.015)
        if p is None or pos == "DH":
            return (0.0, lg_err, 0.0)
        f = p.fielding.get(pos) or {}
        inn = f.get("inn", 0) or 0
        m = max(self.s.regression_scale, 0.05)
        if inn >= 20:
            srd = f.get("srd", 0.0) * inn / (inn + 600.0 * m)
            ch = f.get("ch", 0)
            err = (f.get("e", 0) + REG_ERR_CH * m * lg_err) / (ch + REG_ERR_CH * m)
            arm = 0.0
            lg_arm = (self.lg.get("arm") or {}).get(pos)
            if f.get("arm") and lg_arm:
                arm = min(max((f["arm"] - lg_arm) / 4.0, -2.0), 2.0)
            return (srd, err, arm)
        if pos == p.pos:   # listed primary position without MLB innings (rookie): slightly below average
            return (-0.004, lg_err * 1.15, 0.0)
        sim = any(p.fielding.get(q, {}).get("inn", 0) >= 100 for q in SIMILAR.get(pos, ()))
        pen = OUT_OF_POS_PENALTY.get(pos, -0.02) * (0.5 if sim else 1.0)
        return (pen, lg_err * 1.5, -0.5 if pos in ("LF", "CF", "RF") else 0.0)

    def catcher(self, pid: int):
        """(stolen-base success adjustment, passed balls per PA)."""
        v = self._c.get(pid)
        if v is None:
            p = self.league.players.get(pid)
            f = (p.fielding.get("C") or {}) if p else {}
            lg_cs = self.lg.get("c_cs_rate", 0.22)
            sb, cs = f.get("sb", 0), f.get("cs", 0)
            cs_rate = (cs + 60 * lg_cs) / (sb + cs + 60)
            adjs = [lg_cs - cs_rate]
            if f.get("pop") and self.lg.get("pop"):
                adjs.append((f["pop"] - self.lg["pop"]) * 0.4)
            adj = sum(adjs) / len(adjs)
            if not f.get("inn"):
                adj = 0.03
            pb_inn = self.lg.get("pb_inn", 0.0055)
            pb = (f.get("pb", 0) + 300 * pb_inn) / (f.get("inn", 0) + 300) / 4.3
            v = self._c[pid] = (adj, pb)
        return v

    # ---------------------------------------------------------------- display helper
    def describe_batter(self, pid: int) -> dict:
        r = self.bat(pid)
        out = {"speed": r.speed, "x2": r.x2, "x3": r.x3, "hard": r.hard, "sb_att": r.sb_att, "sb_succ": r.sb_succ}
        for ph in "LR":
            for e, v in zip(("K", "BB", "HBP", "HR", "BIP"), r.pa[ph]):
                out[f"{e} vs {ph}HP"] = v
            out[f"BABIP vs {ph}HP"] = r.babip[ph]
        for t, v in zip(("GB", "LD", "FB", "PU"), r.types):
            out[t] = v
        for t, v in zip(("Pull", "Center", "Oppo"), r.spray):
            out[t] = v
        return out

    def describe_pitcher(self, pid: int) -> dict:
        r = self.pit(pid)
        out = {"pitches/PA": r.np_pa, "stamina (pitches)": r.stamina, "WP/PA": r.wp, "hard": r.hard,
               "starter": r.is_sp}
        for bh in "LR":
            for e, v in zip(("K", "BB", "HBP", "HR", "BIP"), r.pa[bh]):
                out[f"{e} vs {bh}HB"] = v
            out[f"BABIP vs {bh}HB"] = r.babip[bh]
        for t, v in zip(("GB", "LD", "FB", "PU"), r.types):
            out[t] = v
        for t, v in zip(("Pull", "Center", "Oppo"), r.spray):
            out[t] = v
        return out


def form_levels(sd: float):
    """Quantised daily-form multipliers (to keep the matchup cache small)."""
    zs = (-2.0, -1.25, -0.5, 0.0, 0.5, 1.25, 2.0)
    probs = (0.04, 0.12, 0.2, 0.28, 0.2, 0.12, 0.04)
    return [math.exp(sd * z) for z in zs], probs

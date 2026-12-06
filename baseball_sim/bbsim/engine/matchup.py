"""Batter-vs-pitcher matchup model.

Stage 1  K / BB / HBP / HR / ball-in-play           combine(batter, pitcher, league[bh,ph])
         then park factors, home field, times-through-order, daily form.
Stage 2  batted-ball type (GB/LD/FB/PU), spray direction (pull/center/oppo) and
         contact quality (hard / not hard) for balls in play.
Stage 3  hit probability = base(type, contact, direction) x calibration x skill
         x park, plus speed / turf bonuses, minus the responsible fielder's
         success-rate differential (done in game.py, which knows the fielders).

"skill" anchors the batted-ball model to the matchup's combined BABIP
(``babip_anchor`` = 1) or leaves it to batted-ball physics alone (= 0).
"""
from __future__ import annotations

from ..model.constants import GB, LD, FB, PU
from .combine import combine, combine_binary
from .ratings import Ratings, BatR, PitR

# Base hit probability by type and contact (soft, hard) for non-HR balls in play
H_TABLE = ((0.205, 0.43),   # GB
           (0.56, 0.76),    # LD
           (0.075, 0.25),   # FB
           (0.015, 0.03))   # PU
# Direction multipliers (pull, center, oppo) by type
DIR_MOD = ((0.95, 1.10, 0.97),
           (1.00, 1.00, 1.00),
           (1.04, 0.96, 1.00),
           (1.00, 1.00, 1.00))
# Hard-hit propensity by batted-ball type relative to overall hard-hit rate
HARD_MULT = (0.82, 1.50, 1.12, 0.06)
# Type-conditional spray adjustment (pull, center, oppo): grounders are pulled, flies go the other way
SPRAY_TYPE = ((1.30, 0.95, 0.62), (0.95, 1.05, 1.02), (0.80, 1.02, 1.30), (0.95, 1.05, 1.0))
# Extra-base share of hits (2B, 3B) by type and contact (soft, hard)
XB_TABLE = (((0.03, 0.0), (0.11, 0.004)),
            ((0.15, 0.010), (0.34, 0.03)),
            ((0.30, 0.05), (0.58, 0.11)),
            ((0.0, 0.0), (0.0, 0.0)))
XB_DIR = ((1.05, 0.8), (0.9, 1.5), (1.05, 0.8))  # (2B mult, 3B mult) for pull, center, oppo
SPEED_GB = 0.012   # extra GB hit probability per ft/s of sprint speed above league average


# share of balls in play handled by each fielding position (approximate)
POS_BIP_SHARE = {"P": 0.03, "C": 0.01, "1B": 0.07, "2B": 0.13, "3B": 0.10, "SS": 0.14, "LF": 0.16,
                 "CF": 0.19, "RF": 0.17}


def _combine_np(B, P, l, method, w):
    """Vectorised combine(): B (nb x k), P (np x k), l (k) -> (nb x np x k)."""
    import numpy as np
    Bx, Px = B[:, None, :], P[None, :, :]
    if method == "odds_ratio":
        C = Bx * Px / np.maximum(l, 1e-9)
    elif method == "average":
        C = (Bx + Px) / 2 + 0 * Bx * Px
    elif method == "weighted":
        C = w * Bx + (1 - w) * Px
    elif method == "geometric":
        C = np.sqrt(np.maximum(Bx * Px, 0))
    elif method == "batter":
        C = Bx + 0 * Px
    elif method == "pitcher":
        C = Px + 0 * Bx
    else:
        C = np.broadcast_to(l, (B.shape[0], P.shape[0], len(l))).copy()
    return C / C.sum(-1, keepdims=True)


def calibrate_pa(groups, target, max_iter=30, tolerance=1e-8):
    """Fit four bounded multinomial odds multipliers to weighted matchup rates.

    The fifth (BIP) multiplier is fixed at one for identifiability. Recompute
    the normalizer for every pairing on every iteration.
    """
    import numpy as np
    target = np.asarray(target, dtype=float)
    weights = sum(float(w.sum()) for _, w in groups)
    if weights <= 0:
        return [1.0] * 4
    factors = np.ones(5)
    for _ in range(max_iter):
        rates = np.zeros(5)
        for probs, w in groups:
            adjusted = probs * factors
            adjusted /= adjusted.sum(axis=-1, keepdims=True)
            rates += np.einsum("ijk,ij->k", adjusted, w)
        rates /= weights
        if np.max(np.abs(rates - target)) < tolerance:
            break
        # Update relative to BIP, preserving the original safety bounds.
        ratio = target / np.maximum(rates, 1e-12)
        factors[:4] = np.clip(factors[:4] * ratio[:4] / max(ratio[4], 1e-12), .7, 1.3)
    return factors[:4].tolist()


def extra_base_probs(t, d, hard, m2, m3):
    """Conditional 2B/3B probabilities for a non-infield hit."""
    x2, x3 = XB_TABLE[t][hard]
    p2 = min(max(x2 * XB_DIR[d][0] * m2, 0.0), 0.9)
    p3 = min(max(x3 * XB_DIR[d][1] * m3, 0.0), 0.5)
    total = p2 + p3
    if total > 1:
        p2, p3 = p2 / total, p3 / total
    return p2, p3


def _cum(v):
    out, s = [], 0.0
    for x in v:
        s += x
        out.append(s)
    out[-1] = 1.0
    return tuple(out)


class Profile:
    """Park-independent batted-ball profile of a batter vs a pitcher."""
    __slots__ = ("tcum", "scum", "hard", "exp_babip", "exp_x2", "exp_x3", "types", "spray")


class Matchup:
    __slots__ = ("cum", "probs", "babip", "bip_mult", "skill", "m2", "m3", "prof", "speed_dev")


class MatchupModel:
    def __init__(self, ratings: Ratings):
        self.R = ratings
        self.s = ratings.s
        self._prof = {}
        self._mu = {}
        lgR = ratings
        # global calibration so a league-average matchup reproduces league BABIP / XBH shares
        self.cal = 1.0
        prof = self._make_profile(lgR.lg_types, lgR.lg_hard, lgR.lg_spray, 0.0)
        self.cal = lgR.lg_babip_all / prof.exp_babip
        prof = self._make_profile(lgR.lg_types, lgR.lg_hard, lgR.lg_spray, 0.0)
        self.c2 = lgR.lg_x2 / prof.exp_x2
        self.c3 = lgR.lg_x3 / prof.exp_x3
        self.lg_profile = prof
        self.env = [1.0, 1.0, 1.0, 1.0]
        self.env_babip = 1.0
        # re-centre park factors so the 30 home parks average exactly 1.0 for every component
        self.pf_mean = {}
        parks = [ratings.league.parks[t.venue_id] for t in ratings.league.teams.values()
                 if t.venue_id in ratings.league.parks]
        for k in ("so", "bb", "hr", "bacon", "1b", "2b", "3b"):
            for side in ("All", "L", "R"):
                vals = [p.factor(k, side) for p in parks]
                self.pf_mean[(k, side)] = sum(vals) / len(vals) if vals else 1.0
        if self.s.normalize_environment:
            self._environment()

    def _environment(self):
        """Correction factors so the league's regulars reproduce the league's real outcome rates.

        Averages the *combined* matchup distribution over every lineup-batter x staff-pitcher
        pairing (by handedness), which matters because methods like the odds ratio are non-linear.
        """
        import numpy as np
        R, s = self.R, self.s
        lg = R.league
        # PA per game falls ~0.1 per lineup slot (leadoff ~4.7, ninth ~3.8)
        slot_w = {}
        for t in lg.teams.values():
            for k, (pid, _) in enumerate(t.lineup_R):
                if pid in lg.players:
                    slot_w[pid] = slot_w.get(pid, 0.0) + (1.0 - 0.024 * k)
        batters = list(slot_w)
        staff = []
        for t in lg.teams.values():
            staff += [(p, 0.6 / max(len(t.rotation), 1)) for p in t.rotation if p in lg.players]
            pen = list(dict.fromkeys(p for p in ([t.closer] if t.closer else []) + list(t.bullpen)
                                     if p in lg.players and p not in t.rotation))
            staff += [(p, 0.4 / max(len(pen), 1)) for p in pen]
        share_lhp = R.share_lhp
        deployment_fielders = {}
        # Static-roster simulations must be calibrated to their actual optimized
        # lineups, not to historical PA of players the simulator may never use.
        # When deployment is available, estimate the population from the
        # scheduled starting lineups and the observed workloads of eligible staff.
        if s.historical_exposure_calibration and s.historical_deployment:
            from collections import defaultdict
            historical = [g for g in lg.schedule if g.get("deployment")]
            if len(historical) >= 20 and len(historical) >= .95*len(lg.schedule):
                bat_weights = defaultdict(float)
                staff_ids = set()
                positions = defaultdict(lambda: defaultdict(float))
                for g in lg.schedule:
                    for side in ("away","home"):
                        d = g.get("deployment",{}).get(side)
                        if d is None:
                            t = lg.teams[g[side]]
                            d = {"lineup": t.lineup_R, "starter": None,
                                 "bullpen": list(t.rotation)+list(t.bullpen)+([t.closer] if t.closer else [])}
                        for k,(pid,pos) in enumerate(d["lineup"]):
                            if pid in lg.players:
                                bat_weights[pid] += 1-.024*k
                                positions[pos][pid] += 1
                        staff_ids.update(d["bullpen"])
                        if d["starter"] is not None:
                            staff_ids.add(d["starter"])
                hist_p = [(pid,lg.players[pid].bf) for pid in sorted(staff_ids)
                          if pid in lg.players and lg.players[pid].bf>0]
                if len(bat_weights)>=30 and len(hist_p)>=20 and sum(w for _,w in hist_p)>=10000:
                    slot_w, staff = dict(bat_weights), hist_p
                    batters = list(slot_w)
                    share_lhp = sum(w for pid,w in staff if R.pit(pid).throws=="L")/sum(w for _,w in staff)
                    deployment_fielders = positions
        if len(batters) < 9 or not staff:
            return
        groups = []
        tot_bab = 0.0
        wsum = 0.0
        for ph, share in (("L", share_lhp), ("R", 1 - share_lhp)):
            pits = [(R.pit(p), w) for p, w in staff if R.pit(p).throws == ph]
            if not pits:
                continue
            pw = np.array([w for _, w in pits])
            pw = pw / pw.sum()
            for bh in "LR":
                bs = [R.bat(b) for b in batters]
                bs = [b for b in bs if (b.bats if b.bats in "LR" else ("R" if ph == "L" else "L")) == bh]
                if not bs:
                    continue
                bw_ = np.array([slot_w[b.pid] for b in bs])
                B = np.array([b.pa[ph] for b in bs])                    # nb x 5
                P = np.array([p.pa[bh] for p, _ in pits])              # np x 5
                l = np.array(R.lg_pa[(bh, ph)])
                C = _combine_np(B, P, l, s.pa_method, s.pa_batter_weight)  # nb x np x 5
                frac = share * bw_.sum() / sum(slot_w.values())
                groups.append((C, frac * np.outer(bw_ / bw_.sum(), pw)))
                bb = np.array([b.babip[ph] for b in bs])[:, None]
                pb = np.array([p.babip[bh] for p, _ in pits])[None, :]
                lb = R.lg_babip[(bh, ph)]
                CB = _combine_np(np.stack([bb, 1 - bb], -1)[:, 0, :], np.stack([pb, 1 - pb], -1)[0],
                                 np.array([lb, 1 - lb]), s.babip_method, s.babip_batter_weight)[..., 0]
                tot_bab += frac * float(bw_ @ (CB @ pw)) / bw_.sum()
                wsum += frac
        if wsum <= 0:
            return
        tot_bab /= wsum
        self.env = calibrate_pa(groups, R.lg_pa_all)
        # average defensive quality of the regulars lowers/raises league BABIP
        srd = 0.0
        if s.bip_model == "batted_ball":
            for pos, share in POS_BIP_SHARE.items():
                weights = deployment_fielders.get(pos,{})
                if weights:
                    srd += share * sum(w*R.fld(pid,pos)[0] for pid,w in weights.items()) / sum(weights.values())
                else:
                    vals = [R.fld(pid, p_)[0] for t in lg.teams.values() for pid, p_ in t.lineup_R if p_ == pos]
                    if vals:
                        srd += share * sum(vals) / len(vals)
            srd *= s.defense_weight
        self.env_babip = min(max(R.lg_babip_all / max(tot_bab - srd, 0.1), 0.85), 1.15)

    # ---------------------------------------------------------------- profiles
    def _make_profile(self, types, hard, spray, speed_dev) -> Profile:
        pr = Profile()
        pr.types = list(types)
        pr.spray = list(spray)
        pr.tcum = _cum(types)
        pr.hard = tuple(min(max(hard * HARD_MULT[t], 0.005), 0.95) for t in range(4))
        scum = []
        sprays = []
        for t in range(4):
            v = [spray[d] * SPRAY_TYPE[t][d] for d in range(3)]
            sv = sum(v)
            v = [x / sv for x in v]
            sprays.append(v)
            scum.append(_cum(v))
        pr.scum = tuple(scum)
        eb = ex2 = ex3 = 0.0
        sp = SPEED_GB * speed_dev if self.s.speed_effects else 0.0
        for t in range(4):
            pt = types[t]
            for d in range(3):
                pd = sprays[t][d]
                for q in (0, 1):
                    pq = pr.hard[t] if q else 1 - pr.hard[t]
                    h = self.cal * H_TABLE[t][q] * DIR_MOD[t][d]
                    if t == GB:
                        h += sp * (0.5 if q else 1.0)
                    h = min(max(h, 0.003), 0.95)
                    w = pt * pd * pq
                    eb += w * h
                    p2, p3 = extra_base_probs(t, d, q, 1.0, 1.0)
                    eligible = 0.7 if t == GB and not q else 1.0
                    ex2 += w * h * p2 * eligible
                    ex3 += w * h * p3 * eligible
        pr.exp_babip = eb
        pr.exp_x2 = ex2 / eb
        pr.exp_x3 = ex3 / eb
        return pr

    def profile(self, b: BatR, p: PitR) -> Profile:
        key = (b.pid, p.pid)
        pr = self._prof.get(key)
        if pr is None:
            s, R = self.s, self.R
            types = combine(b.types, p.types, R.lg_types, s.bb_method, s.bb_batter_weight)
            hard = combine_binary(b.hard, p.hard, R.lg_hard, s.contact_method, s.contact_batter_weight)
            spray = combine(b.spray, p.spray, R.lg_spray, s.spray_method, s.spray_batter_weight)
            pr = self._prof[key] = self._make_profile(types, hard, spray, b.speed - R.lg_speed)
        return pr

    # ---------------------------------------------------------------- stage 1
    def matchup(self, b: BatR, p: PitR, park, home: bool, tto: float = 0.0, fb: float = 1.0,
                fp: float = 1.0) -> Matchup:
        key = (b.pid, p.pid, park.id if park else 0, home, tto, fb, fp)
        mu = self._mu.get(key)
        if mu is not None:
            return mu
        s, R = self.s, self.R
        ph = p.throws
        bh = b.bats if b.bats in ("L", "R") else ("R" if ph == "L" else "L")
        v = combine(b.pa[ph], p.pa[bh], R.lg_pa[(bh, ph)], s.pa_method, s.pa_batter_weight)
        target = combine_binary(b.babip[ph], p.babip[bh], R.lg_babip[(bh, ph)], s.babip_method,
                                s.babip_batter_weight) * self.env_babip
        e = self.env
        v = [v[0] * e[0], v[1] * e[1], v[2] * e[2], v[3] * e[3], v[4]]
        pf = {}
        if park is not None and s.park_effects:
            side = bh if s.park_by_hand else "All"
            st = s.park_strength
            for k in ("so", "bb", "hr", "bacon", "1b", "2b", "3b"):
                pf[k] = max(0.05, 1.0 + st * (park.factor(k, side) / self.pf_mean.get((k, side), 1.0) - 1.0))
        g = lambda k: pf.get(k, 1.0)  # noqa: E731
        h = s.home_field_adv / 2.0
        hf = (1 + h) if home else (1 - h)
        t = tto
        q = fb / fp
        up = hf * (1 + t) * q            # multiplier on batter-positive events
        down = (1 / hf) * (1 - t) / q    # multiplier on strikeouts
        v = [v[0] * g("so") * down, v[1] * g("bb") * up, v[2], v[3] * g("hr") * up, v[4]]
        if s.action_calibration:
            v[0] *= min(1.3,max(.7,s.action_k))
            v[1] *= min(1.3,max(.7,s.action_bb))
            v[3] *= min(1.3,max(.7,s.action_hr))
            # Adjust contact odds, not the already sampled outcome.
            p0 = min(.999,max(.001,target))
            w = min(1.3,max(.7,s.action_babip))
            target = w*p0/(1-p0+w*p0)
        sv = sum(v)
        v = [x / sv for x in v]
        mu = Matchup()
        mu.probs = tuple(v)
        mu.cum = _cum(v)
        mu.babip = target
        mu.bip_mult = g("bacon") * (hf ** 0.5) * (1 + t / 2) * (q ** 0.5)
        prof = self.profile(b, p)
        mu.prof = prof
        a = s.babip_anchor
        mu.skill = (target / prof.exp_babip) ** a
        # extra-base hit multipliers (anchored to batter's regressed XBH shares)
        m2 = (b.x2 / prof.exp_x2) ** a * self.c2 ** (1 - a)
        m3 = (b.x3 / prof.exp_x3) ** a * self.c3 ** (1 - a)
        if pf:
            m2 *= g("2b") / g("1b")
            m3 *= g("3b") / g("1b")
        if s.action_calibration:
            m2 *= min(1.3,max(.7,s.action_x2))
            m3 *= min(1.3,max(.7,s.action_x3))
        mu.m2, mu.m3 = m2, m3
        mu.speed_dev = b.speed - R.lg_speed
        self._mu[key] = mu
        return mu

    # ---------------------------------------------------------------- analytics for the GUI
    def breakdown(self, b: BatR, p: PitR, park, home: bool = False, fielding_srd: float = 0.0) -> dict:
        """Expected per-PA outcome probabilities of a matchup (no randomness)."""
        mu = self.matchup(b, p, park, home)
        prof = mu.prof
        k, bb, hbp, hr, bip = mu.probs
        turf = self.s.turf_gb_bonus if (park is not None and "rtificial" in (park.turf or "")) else 0.0
        hit_on_bip = x2 = x3 = 0.0
        by_type = []
        for t in range(4):
            th = 0.0
            sprays = [prof.spray[d] * SPRAY_TYPE[t][d] for d in range(3)]
            ss = sum(sprays)
            for d in range(3):
                pd = sprays[d] / ss
                for qq in (0, 1):
                    pq = prof.hard[t] if qq else 1 - prof.hard[t]
                    ph_ = self.hit_prob(mu, t, d, qq, turf, fielding_srd)
                    w = prof.types[t] * pd * pq
                    th += pd * pq * ph_
                    hit_on_bip += w * ph_
                    p2, p3 = extra_base_probs(t, d, qq, mu.m2, mu.m3)
                    eligible = 0.7 if t == GB and not qq else 1.0
                    x2 += w * ph_ * p2 * eligible
                    x3 += w * ph_ * p3 * eligible
            by_type.append(th)
        hits_bip = bip * hit_on_bip
        d2, d3 = bip * x2, bip * x3
        s1 = hits_bip - d2 - d3
        ab = 1 - bb - hbp
        h = s1 + d2 + d3 + hr
        return {
            "K": k, "BB": bb, "HBP": hbp, "HR": hr, "BIP": bip, "1B": s1, "2B": d2, "3B": d3,
            "BIP out": bip - hits_bip, "target BABIP": mu.babip, "model BABIP": hit_on_bip,
            "AVG": h / ab if ab else 0, "OBP": h + bb + hbp,
            "SLG": (s1 + 2 * d2 + 3 * d3 + 4 * hr) / ab if ab else 0,
            "GB%": prof.types[0], "LD%": prof.types[1], "FB%": prof.types[2], "PU%": prof.types[3],
            "Pull%": prof.spray[0], "Cent%": prof.spray[1], "Oppo%": prof.spray[2],
            "Hard%": sum(prof.types[t] * prof.hard[t] for t in range(4)),
            "hit% GB": by_type[0], "hit% LD": by_type[1], "hit% FB": by_type[2], "hit% PU": by_type[3],
        }

    def hit_prob(self, mu: Matchup, t: int, d: int, hard: int, turf: float, srd: float) -> float:
        s = self.s
        if s.bip_model == "player_babip":
            return min(max(mu.babip * mu.bip_mult, 0.01), 0.9)
        h = self.cal * H_TABLE[t][hard] * DIR_MOD[t][d]
        if t == GB:
            if s.speed_effects:
                h += SPEED_GB * mu.speed_dev * (0.5 if hard else 1.0)
            h += turf
        h = h * mu.skill * mu.bip_mult - srd * s.defense_weight
        return min(max(h, 0.003), 0.95)

"""Single-game simulation at plate-appearance resolution.

Each PA:  pre-PA events (steal attempts, wild pitches)  ->  stage-1 outcome
(K/BB/HBP/HR/ball in play)  ->  for balls in play: batted-ball type, direction,
contact quality, responsible fielder, hit/out (fielder skill), hit type,
errors  ->  baserunning (runner speed, outfield arm, outs)  ->  manager
decisions (pitch counts, times through the order, bullpen roles).
"""
from __future__ import annotations

import random
from typing import Optional

from ..model.constants import GB, LD, FB, PU
from .matchup import MatchupModel, extra_base_probs
from .ratings import form_levels, odds_adjust

BAT_FIELDS = ("PA", "AB", "R", "H", "1B", "2B", "3B", "HR", "RBI", "BB", "HBP", "K", "SF", "GIDP",
              "SB", "CS", "ROE", "LOB")
PIT_FIELDS = ("G", "GS", "BF", "OUTS", "H", "R", "ER", "BB", "HBP", "K", "HR", "NP", "W", "L", "SV",
              "HLD", "BS", "WP", "GF")
EV_PITCH = (1.27, 1.48, 0.88, 0.88, 0.85)   # relative pitches per PA by outcome (K, BB, HBP, HR, BIP)
TYPE_NAME = ("GB", "LD", "FB", "PU")
OUT_VERB = ("grounds out", "lines out", "flies out", "pops out")
HIT_VERB = {1: "singles", 2: "doubles", 3: "triples", 4: "homers"}
ADV = 1.5  # ft/s of sprint speed per unit of runner speed factor
ERR_SCALE = 2.3  # errors per chance -> errors per fielded out
STEAL_PA = 1.0   # attempts per time on base -> per plate appearance
TTO_MIX = (0.38, 0.37, 0.25)  # share of a starter's batters faced 1st/2nd/3rd+ time through
RUNNERS_ON_SHARE = 0.47  # share of plate appearances that start with a runner on base (measured in sim)


def new_bat_line():
    return dict.fromkeys(BAT_FIELDS, 0)


def new_pit_line():
    return dict.fromkeys(PIT_FIELDS, 0)


class TeamGame:
    """Mutable in-game state for one team."""

    def __init__(self, abbr: str, lineup: list, starter: int, bullpen: list, closer: Optional[int],
                 setup: list, ratings, settings, rng):
        self.abbr = abbr
        self.order = [pid for pid, _ in lineup]
        self.def_at = {pos: pid for pid, pos in lineup if pos != "DH"}
        self.pos_of = {pid: pos for pid, pos in lineup}
        self.idx = 0
        self.runs = 0
        self.hits = 0
        self.errors = 0
        self.line = []
        self.R = ratings
        self.s = settings
        self.rng = rng
        self.bullpen = [p for p in bullpen if p != starter and p != closer]
        self.closer = closer if closer != starter else None
        self.setup = [p for p in setup if p in self.bullpen]
        self.bat_lines = {pid: new_bat_line() for pid in self.order}
        self.pit_lines = {}
        self.fld_errors = {}
        self.used = []
        self.entry = {}
        self.starter = starter
        sp = ratings.pit(starter)
        mean = sp.stamina * settings.starter_pitch_mult
        self.limit = min(max(rng.gauss(mean, 8.0), 40.0), 125.0)
        self.starter_bf = 0
        self.pitcher = None
        self.role = "SP"
        self.outing_np = 0
        self.outing_outs = 0
        self.outing_runs = 0
        self.form = {}

    def bring_in(self, pid: int, role: str, lead: int, runners_on: int, inning: int):
        if self.pitcher is not None and self.pitcher in self.entry:
            self.entry[self.pitcher]["exit_lead"] = lead
        self.pitcher = pid
        self.role = role
        self.used.append(pid)
        self.outing_np = self.outing_outs = self.outing_runs = 0
        line = self.pit_lines.setdefault(pid, new_pit_line())
        line["G"] = 1
        save_sit = lead > 0 and (lead <= 3 or lead <= runners_on + 2)
        self.entry[pid] = {"lead": lead, "save_sit": save_sit, "tying": lead > 0 and lead <= runners_on + 2,
                           "bs": False, "exit_lead": None, "inning": inning}
        self.def_at["P"] = pid


class Game:
    def __init__(self, model: MatchupModel, park, away: TeamGame, home: TeamGame, rng: random.Random,
                 game_id: str = "", date: str = "", log_pbp: bool = False, log_bb: bool = False,
                 log_events: bool = False):
        self.M = model
        self.R = model.R
        self.s = model.s
        self.park = park
        self.away, self.home = away, home
        self.rng = rng
        self.rnd = rng.random
        self.game_id, self.date = game_id, date
        self.log_events = log_events
        self.log_pbp, self.log_bb = log_pbp or log_events, log_bb
        self.pbp = []
        self.bb_log = []
        # structured event log (used by the retro game viewer)
        self.events = []
        self._ev = None
        self._notes = []
        self._scored = []
        # earned-run reconstruction: outs at the start of the current play + errors that should have been outs
        self.pa_outs = 0
        self.roe_half = 0
        self.go_ahead = None
        self.inning = 1
        self.top = True
        self.turf = self.s.turf_gb_bonus if (park is not None and "rtificial" in (park.turf or "")) else 0.0
        self.lg_speed = self.R.lg_speed
        self.tied = False
        # daily form
        if self.s.daily_form_sd > 0:
            levels, probs = form_levels(self.s.daily_form_sd)
            for tm in (away, home):
                for pid in list(tm.order) + [tm.starter] + tm.bullpen + ([tm.closer] if tm.closer else []):
                    r = self.rnd()
                    acc = 0.0
                    for lv, pr in zip(levels, probs):
                        acc += pr
                        if r <= acc:
                            break
                    tm.form[pid] = lv
        away.bring_in(away.starter, "SP", 0, 0, 1)
        home.bring_in(home.starter, "SP", 0, 0, 1)
        away.pit_lines[away.starter]["GS"] = 1
        home.pit_lines[home.starter]["GS"] = 1

    # ------------------------------------------------------------------ utilities
    def name(self, pid) -> str:
        p = self.R.league.players.get(pid)
        return p.name if p else str(pid)

    def note(self, txt: str):
        if self.log_pbp:
            half = "Top" if self.top else "Bot"
            self.pbp.append(f"{half} {self.inning}: {txt}")
            if self._ev is not None:
                self._notes.append(txt)

    # ------------------------------------------------------------------ structured events
    def snap(self, outs: int, bases) -> dict:
        return {"outs": outs, "bases": [b[0] if b else None for b in bases],
                "score": [self.away.runs, self.home.runs]}

    def begin_ev(self, kind: str, outs: int, bases, **kw):
        if self.log_events:
            self._notes, self._scored = [], []
            self._ev = {"type": kind, "inning": self.inning, "top": self.top, "before": self.snap(outs, bases), **kw}

    def tag(self, **kw):
        if self._ev is not None:
            self._ev.update(kw)

    def end_ev(self, outs: int, bases, keep: bool = True):
        e, self._ev = self._ev, None
        if e is not None and keep:
            e["after"] = self.snap(outs, bases)
            e["scored"] = list(self._scored)
            e["text"] = list(self._notes)
            self.events.append(e)

    def emit(self, kind: str, outs: int = 0, bases=(None, None, None), **kw):
        """An instantaneous event (inning start, pitching change, game end)."""
        if self.log_events:
            s = self.snap(outs, bases)
            self.events.append({"type": kind, "inning": self.inning, "top": self.top, "before": s, "after": s,
                                "scored": [], "text": [], **kw})

    def walkoff_over(self) -> bool:
        return not self.top and self.inning >= 9 and self.home.runs > self.away.runs

    def speed_f(self, pid) -> float:
        if not self.s.speed_effects:
            return 0.0
        return (self.R.bat(pid).speed - self.lg_speed) / ADV

    # ------------------------------------------------------------------ scoring
    def score(self, bat: TeamGame, fld: TeamGame, runners: list, batter: Optional[int], rbi: bool = True,
              hr: bool = False, unearned: bool = False) -> list:
        """Credit runs. Returns the runners actually credited.

        Walk-off rule (MLB 9.06(f)): once the home team takes the lead in its last at-bat, only a home run lets
        further runners score. Earned runs: a run is unearned if the runner reached on an error/ghost-runner
        rule, if it scores on a passed ball, or if the inning would already have ended without the errors.
        """
        done = []
        for rn in runners:
            if not hr and self.walkoff_over():
                break
            pid, resp, earned = rn
            if unearned or self.pa_outs + self.roe_half >= 3:
                earned = False
            done.append(rn)
            if self._ev is not None:
                self._scored.append(pid)
            d0 = self.home.runs - self.away.runs
            bat.runs += 1
            bat.line[-1] += 1
            if pid in bat.bat_lines:
                bat.bat_lines[pid]["R"] += 1
            pl = fld.pit_lines.get(resp)
            if pl is not None:
                pl["R"] += 1
                if earned:
                    pl["ER"] += 1
            if resp == fld.pitcher:
                fld.outing_runs += 1
            if rbi and batter is not None:
                bat.bat_lines[batter]["RBI"] += 1
            d1 = self.home.runs - self.away.runs
            sign = 1 if bat is self.home else -1
            b0, b1 = sign * d0, sign * d1  # batting team's margin before/after
            if b0 <= 0 < b1:
                self.go_ahead = (bat, bat.pitcher, resp)
            if -b0 > 0 >= -b1:  # fielding team's lead lost
                e = fld.entry.get(fld.pitcher)
                if e and e["save_sit"] and not e["bs"]:
                    e["bs"] = True
                    fld.pit_lines[fld.pitcher]["BS"] += 1
        return done

    # ------------------------------------------------------------------ manager
    def lead_of(self, tm: TeamGame) -> int:
        other = self.home if tm is self.away else self.away
        return tm.runs - other.runs

    def choose_reliever(self, tm: TeamGame, lead: int):
        used = tm.used
        avail = [p for p in tm.bullpen if p not in used]
        closer = tm.closer if tm.closer is not None and tm.closer not in used else None
        setup = [p for p in tm.setup if p not in used]
        middle = [p for p in avail if p not in setup] or avail
        inning = self.inning
        if not avail and closer is None:
            return None, None
        if self.s.use_closer and closer is not None and inning >= 9 and (0 < lead <= 3 or (lead == 0 and inning >= 9)):
            return closer, "CL"
        if inning >= 7 and -1 <= lead <= 3 and setup:
            return setup[0], "SU"
        if not avail:
            return closer, "CL"
        if lead >= 5 or lead <= -4:
            return middle[-1], "MOP"
        if inning <= 5:
            best = max(middle, key=lambda p: self.R.pit(p).stamina)
            return best, "LR"
        return middle[0], "MR"

    def change_pitcher(self, tm: TeamGame, bases):
        lead = self.lead_of(tm)
        pid, role = self.choose_reliever(tm, lead)
        if pid is None:
            return False
        runners_on = sum(1 for b in bases if b)
        self.note(f"Pitching change: {self.name(pid)} replaces {self.name(tm.pitcher)}")
        self.emit("pitching", self.pa_outs, bases, team=tm.abbr, pitcher=pid, replaces=tm.pitcher, role=role)
        tm.bring_in(pid, role, lead, runners_on, self.inning)
        return True

    def reliever_limit(self, tm: TeamGame) -> int:
        base = self.s.reliever_max_pitches
        if tm.role == "LR":
            return int(base * 1.8)
        if tm.role == "MOP":
            return int(base * 1.6)
        return base

    def pre_half_manager(self, tm: TeamGame):
        lead = self.lead_of(tm)
        cur = tm.pitcher
        changed = False
        if cur != tm.starter:
            multi = tm.role in ("LR", "MOP") and tm.outing_np < self.reliever_limit(tm) - 12 and \
                tm.outing_outs < (6 if tm.role == "LR" else 4)
            if tm.role == "CL" and self.inning >= 9 and tm.outing_outs < 3:
                multi = True
            # one-inning relievers: also replaced when they finished an earlier inning they entered mid-way
            carried = tm.entry[cur]["inning"] < self.inning and tm.outing_np >= 10 and self.rnd() < 0.65
            if (tm.outing_outs >= 3 or carried) and not multi:
                changed = self.change_pitcher(tm, (None, None, None))
        else:
            np_ = tm.pit_lines[cur]["NP"]
            if np_ >= tm.limit - 8:
                changed = self.change_pitcher(tm, (None, None, None))
        if not changed and self.s.use_closer and self.inning >= 9 and 0 < lead <= 3 and tm.closer is not None \
                and tm.pitcher != tm.closer and tm.closer not in tm.used:
            self.note(f"Closer {self.name(tm.closer)} enters")
            self.emit("pitching", 0, (None, None, None), team=tm.abbr, pitcher=tm.closer, replaces=tm.pitcher,
                      role="CL")
            tm.bring_in(tm.closer, "CL", lead, 0, self.inning)
        elif not changed and tm.pitcher == tm.starter and self.inning >= 7 and 0 < lead <= 3 \
                and tm.pit_lines[tm.pitcher]["NP"] > 0.85 * tm.limit:
            self.change_pitcher(tm, (None, None, None))

    def mid_manager(self, tm: TeamGame, bases):
        cur = tm.pitcher
        if cur == tm.starter:
            s = self.s
            np_ = tm.pit_lines[cur]["NP"]
            # a starter who is cruising (<= 1 run, well under his limit) may face the order a 4th time
            cruising = tm.outing_runs <= 1 and np_ < tm.limit - 15
            if np_ >= tm.limit or tm.outing_runs >= s.starter_hook_runs or \
                    (s.max_times_through and tm.starter_bf >= 9 * s.max_times_through and not cruising):
                self.change_pitcher(tm, bases)
        else:
            lim = self.reliever_limit(tm)
            run_lim = 5 if tm.role in ("MOP", "LR") else 2
            if tm.outing_np >= lim or tm.outing_runs >= run_lim:
                self.change_pitcher(tm, bases)

    # ------------------------------------------------------------------ game flow
    def play(self) -> dict:
        s = self.s
        inning = 1
        while True:
            self.inning = inning
            self.top = True
            self.half(self.away, self.home)
            if inning >= 9 and self.home.runs > self.away.runs:
                self.home.line.append(None)  # bottom half not played
                break
            self.top = False
            self.half(self.home, self.away)
            if inning >= 9 and self.home.runs != self.away.runs:
                break
            if inning >= s.max_innings:
                self.tied = True
                break
            inning += 1
        self.emit("final", 0, (None, None, None))
        return self.result()

    def half(self, bat: TeamGame, fld: TeamGame):
        s = self.s
        rnd = self.rnd
        bat.line.append(0)
        outs = 0
        self.pa_outs = self.roe_half = 0
        self.pre_half_manager(fld)
        bases = [None, None, None]
        self.emit("half", 0, bases, bat=bat.abbr, fld=fld.abbr, pitcher=fld.pitcher,
                  defense={pos: pid for pos, pid in fld.def_at.items()})
        if self.inning >= 10 and s.extra_inning_runner:
            ghost = bat.order[(bat.idx - 1) % len(bat.order)]
            self.begin_ev("ghost", 0, bases, runner=ghost)
            bases[1] = (ghost, fld.pitcher, False)
            self.note(f"{self.name(ghost)} placed on 2nd")
            self.end_ev(0, bases)
        catcher = fld.def_at.get("C")
        c_adj, pb_rate = self.R.catcher(catcher) if catcher is not None else (0.0, 0.001)
        while outs < 3:
            if self.walkoff_over():
                break
            self.pa_outs = outs
            if outs > 0 or bases != [None, None, None]:
                self.mid_manager(fld, bases)
            # ---- pre-PA events
            if bases[0] or bases[1] or bases[2]:
                if s.wild_pitches:
                    # ratings are per batter faced; these events can only happen with runners on
                    p_wp = self.R.pit(fld.pitcher).wp / RUNNERS_ON_SHARE
                    p_pb = pb_rate / RUNNERS_ON_SHARE
                    r = rnd()
                    if r < p_wp + p_pb:
                        passed = r >= p_wp
                        self.begin_ev("pb" if passed else "wp", outs, bases)
                        if not passed:
                            fld.pit_lines[fld.pitcher]["WP"] += 1
                        scored = [bases[2]] if bases[2] else []
                        bases = [None, bases[0], bases[1]]
                        self.note("Passed ball, runners advance" if passed else "Wild pitch, runners advance")
                        self.score(bat, fld, scored, None, rbi=False, unearned=passed)
                        self.end_ev(outs, bases)
                        if self.walkoff_over():
                            break
                if s.steals:
                    before = (list(bases), outs)
                    self.begin_ev("steal", outs, bases)
                    outs = self.steal(bat, fld, bases, outs, c_adj)
                    self.end_ev(outs, bases, keep=(list(bases), outs) != before)
                    if outs >= 3:
                        break
            batter = bat.order[bat.idx]
            self.begin_ev("pa", outs, bases, batter=batter, pitcher=fld.pitcher, slot=bat.idx)
            outs = self.plate_appearance(bat, fld, batter, bases, outs)
            self.end_ev(outs, bases)
            bat.idx = (bat.idx + 1) % len(bat.order)
        bat.lob = getattr(bat, "lob", 0) + sum(1 for b in bases if b)

    def context_probability(self, action, p, bat, outs, speed=0., arm=0., hard=False):
        if not self.s.contextual_actions:
            return p
        from .context_model import correction
        report=self.R.league.meta.get("context_model",{})
        if report.get("format")!="bbsim-context-1" or report.get("through",self.R.league.season)>=self.R.league.season:
            return p
        return correction(report,action,p,outs=outs,inning=self.inning,
                          margin=self.lead_of(bat),speed=speed,arm=arm,hard=hard)

    def steal(self, bat: TeamGame, fld: TeamGame, bases, outs, c_adj):
        rnd = self.rnd
        diff = self.lead_of(bat)
        ctx = 0.45 if (diff <= -4 or diff >= 5) else 1.0
        if bases[0] and not bases[1]:
            r = self.R.bat(bases[0][0])
            if rnd() < self.context_probability('steal_attempt', min(1.,r.sb_att / STEAL_PA * self.s.steal_mult * ctx), bat, outs, self.speed_f(bases[0][0]), c_adj):
                succ = min(max(odds_adjust(r.sb_succ + c_adj, self.s.steal_success_logit), 0.35), 0.97)
                runner = bases[0]
                bases[0] = None
                succ = self.context_probability('steal_success',succ,bat,outs,self.speed_f(runner[0]),c_adj)
                if rnd() < succ:
                    bases[1] = runner
                    bat.bat_lines[runner[0]]["SB"] += 1
                    self.note(f"{self.name(runner[0])} steals 2nd")
                else:
                    bat.bat_lines[runner[0]]["CS"] += 1
                    outs += 1
                    fld.pit_lines[fld.pitcher]["OUTS"] += 1
                    fld.outing_outs += 1
                    self.note(f"{self.name(runner[0])} caught stealing 2nd")
        elif bases[1] and not bases[2] and outs < 2:
            r = self.R.bat(bases[1][0])
            if rnd() < self.context_probability('steal_attempt', min(1.,r.sb_att / STEAL_PA * 0.12 * self.s.steal_mult * ctx), bat, outs, self.speed_f(bases[1][0]), c_adj):
                succ = min(max(odds_adjust(r.sb_succ + c_adj - 0.03, self.s.steal_success_logit), 0.35), 0.97)
                runner = bases[1]
                bases[1] = None
                succ = self.context_probability('steal_success',succ,bat,outs,self.speed_f(runner[0]),c_adj)
                if rnd() < succ:
                    bases[2] = runner
                    bat.bat_lines[runner[0]]["SB"] += 1
                    self.note(f"{self.name(runner[0])} steals 3rd")
                else:
                    bat.bat_lines[runner[0]]["CS"] += 1
                    outs += 1
                    fld.pit_lines[fld.pitcher]["OUTS"] += 1
                    fld.outing_outs += 1
                    self.note(f"{self.name(runner[0])} caught stealing 3rd")
        return outs

    # ------------------------------------------------------------------ plate appearance
    def plate_appearance(self, bat: TeamGame, fld: TeamGame, batter: int, bases: list, outs: int) -> int:
        s, rnd, R = self.s, self.rnd, self.R
        pid = fld.pitcher
        b = R.bat(batter)
        p = R.pit(pid)
        # times through order / fatigue
        t = 0.0
        if pid == fld.starter:
            if s.tto_penalty:
                # centred: season stats already average over trips through the order
                lvl = fld.starter_bf // 9
                t = (s.tto_3rd if lvl >= 2 else (s.tto_2nd if lvl == 1 else 0.0)) - TTO_MIX[1] * s.tto_2nd \
                    - TTO_MIX[2] * s.tto_3rd
            over = fld.pit_lines[pid]["NP"] - fld.limit
            if over > 0 and s.fatigue_per_10 > 0:
                t += s.fatigue_per_10 * (int(over // 10) + 1)
            fld.starter_bf += 1
        t = round(min(max(t, -0.2), 0.4), 4)
        fb = bat.form.get(batter, 1.0)
        fp = fld.form.get(pid, 1.0)
        mu = self.M.matchup(b, p, self.park, bat is self.home, t, fb, fp)
        r = rnd()
        cum = mu.cum
        ev = 0 if r < cum[0] else 1 if r < cum[1] else 2 if r < cum[2] else 3 if r < cum[3] else 4
        bl = bat.bat_lines[batter]
        pl = fld.pit_lines[pid]
        # Matchup-weight the outcome multipliers to preserve the pitcher's overall NP/PA.
        pitch_scale = sum(a * b for a, b in zip(mu.probs, EV_PITCH))
        minimum = 3 if ev == 0 else 4 if ev == 1 else 1
        np_ = max(minimum, int(p.np_pa * EV_PITCH[ev] / pitch_scale +
                               (rnd() + rnd() + rnd() - 1.5) * 1.6 + 0.5))
        pl["NP"] += np_
        fld.outing_np += np_
        pl["BF"] += 1
        bl["PA"] += 1
        self.tag(np=np_, res=("K", "BB", "HBP", "HR", "BIP")[ev])
        bname = self.name(batter) if self.log_pbp else ""
        if ev == 0:  # strikeout
            bl["AB"] += 1
            bl["K"] += 1
            pl["K"] += 1
            outs += 1
            pl["OUTS"] += 1
            fld.outing_outs += 1
            self.note(f"{bname} strikes out")
            return outs
        if ev in (1, 2):  # walk / HBP
            if ev == 1:
                bl["BB"] += 1
                pl["BB"] += 1
                self.note(f"{bname} walks")
            else:
                bl["HBP"] += 1
                pl["HBP"] += 1
                self.note(f"{bname} hit by pitch")
            scored = self.force_advance(bases, (batter, pid, True))
            self.score(bat, fld, scored, batter)
            return outs
        if ev == 3:  # home run
            bl["AB"] += 1
            bl["H"] += 1
            bl["HR"] += 1
            pl["H"] += 1
            pl["HR"] += 1
            bat.hits += 1
            scored = [x for x in bases if x] + [(batter, pid, True)]
            bases[0] = bases[1] = bases[2] = None
            # always drawn (not only when logging) so a game is identical with or without logs
            t_ = FB if rnd() < 0.78 else LD
            d_ = 0 if rnd() < 0.62 else (1 if rnd() < 0.7 else 2)
            phi = self.angle(d_, b, p)
            of = self.locate_of(phi)
            self.tag(bb=TYPE_NAME[t_], phi=round(phi, 1), hard=True, pos=of, fielder=fld.def_at.get(of))
            self.note(f"{bname} homers to {of}" + (f" ({len(scored)} run{'s' if len(scored) > 1 else ''})"))
            self.log_ball(batter, pid, t_, d_, phi, True, of, "HR")
            self.score(bat, fld, scored, batter, hr=True)
            return outs
        return self.ball_in_play(bat, fld, batter, b, p, mu, bases, outs, bl, pl)

    def angle(self, d: int, b, p) -> float:
        a = -45.0 + 30.0 * d + 30.0 * self.rnd()
        bh = b.bats if b.bats in ("L", "R") else ("R" if p.throws == "L" else "L")
        return a if bh == "R" else -a   # negative = third-base / left-field side

    def log_ball(self, batter, pitcher, t, d, phi, hard, pos, result):
        if self.log_bb:
            self.bb_log.append((self.game_id, self.inning, batter, pitcher, TYPE_NAME[t], ("pull", "cent", "oppo")[d],
                                round(phi, 1), int(hard), pos, result))

    @staticmethod
    def locate_infield(phi: float, rnd, allow_p: bool = True) -> str:
        if phi < -28:
            return "3B"
        if phi < -4:
            return "SS"
        if phi < 4:
            if allow_p and rnd() < 0.22:
                return "P"
            return "SS" if rnd() < 0.5 else "2B"
        if phi < 28:
            return "2B"
        return "1B"

    @staticmethod
    def locate_of(phi: float) -> str:
        return "LF" if phi < -15 else ("CF" if phi <= 15 else "RF")

    # ------------------------------------------------------------------ balls in play
    def ball_in_play(self, bat, fld, batter, b, p, mu, bases, outs, bl, pl) -> int:
        rnd, s = self.rnd, self.s
        prof = mu.prof
        r = rnd()
        tc = prof.tcum
        t = 0 if r < tc[0] else 1 if r < tc[1] else 2 if r < tc[2] else 3
        sc = prof.scum[t]
        r = rnd()
        d = 0 if r < sc[0] else 1 if r < sc[1] else 2
        phi = self.angle(d, b, p)
        hard = rnd() < prof.hard[t]
        # responsible fielder
        if t == GB:
            pos = self.locate_infield(phi, rnd)
        elif t == PU:
            pos = "C" if rnd() < 0.08 else self.locate_infield(phi, rnd, False)
        elif t == LD:
            pos = self.locate_infield(phi, rnd, False) if (not hard and rnd() < 0.35) else self.locate_of(phi)
        else:
            pos = self.locate_infield(phi, rnd, False) if (not hard and rnd() < 0.12) else self.locate_of(phi)
        fid = fld.def_at.get(pos)
        srd, err, arm = self.R.fld(fid, pos) if fid is not None else (0.0, 0.015, 0.0)
        ph = self.M.hit_prob(mu, t, d, int(hard), self.turf, srd)
        bname = self.name(batter) if self.log_pbp else ""
        self.tag(bb=TYPE_NAME[t], phi=round(phi, 1), hard=bool(hard), pos=pos, fielder=fid)
        if rnd() < ph:
            # ---------------- base hit
            infield_hit = t == GB and not hard and rnd() < 0.30
            of = self.locate_of(phi)
            if infield_hit:
                nb = 1
                of = pos
            else:
                p2, p3 = extra_base_probs(t, d, int(hard), mu.m2, mu.m3)
                r = rnd()
                nb = 3 if r < p3 else (2 if r < p3 + p2 else 1)
            arm_of = self.R.fld(fld.def_at.get(of), of)[2] if (s.arm_effects and of in ("LF", "CF", "RF")) else 0.0
            br = (batter, fld.pitcher, True)
            before = list(bases)
            scored, extra_outs = self.advance_on_hit(nb, bases, br, outs, of, arm_of, infield_hit, bat, fld)
            credited = self.score(bat, fld, scored, batter)
            if self.walkoff_over():
                # the game ends when the winning run scores: no later outs, and the batter is credited only
                # with as many bases as the winning runner advanced (MLB rule 9.06(f))
                extra_outs = 0
                if nb > 1 and credited:
                    idx = next((i for i, x in enumerate(before) if x is credited[-1]), None)
                    if idx is not None and 3 - idx < nb:
                        nb = 3 - idx
                        for i in range(3):
                            if bases[i] is br:
                                bases[i] = None
                        bases[nb - 1] = br
            else:
                extra_outs = min(extra_outs, 3 - outs)
            if extra_outs:
                outs += extra_outs
                pl["OUTS"] += extra_outs
                fld.outing_outs += extra_outs
            bl["AB"] += 1
            bl["H"] += 1
            bl[("1B", "2B", "3B")[nb - 1]] += 1
            pl["H"] += 1
            bat.hits += 1
            self.tag(res=("1B", "2B", "3B")[nb - 1], pos=of, fielder=fld.def_at.get(of), infield_hit=infield_hit)
            self.log_ball(batter, fld.pitcher, t, d, phi, hard, of, ("1B", "2B", "3B")[nb - 1])
            self.note(f"{bname} {HIT_VERB[nb]} to {of} ({TYPE_NAME[t]}{', hard' if hard else ''})"
                      + (" - infield hit" if infield_hit else ""))
            return outs
        # ---------------- fielded: error or out
        if s.errors and rnd() < err * ERR_SCALE * s.error_mult * (1.0 if t == GB else 0.5):
            fld.errors += 1
            self.roe_half += 1
            self.tag(res="E")
            if fid is not None:
                fld.fld_errors[fid] = fld.fld_errors.get(fid, 0) + 1
            bl["AB"] += 1
            bl["ROE"] += 1
            self.log_ball(batter, fld.pitcher, t, d, phi, hard, pos, "E")
            self.note(f"{bname} reaches on error by {pos}")
            br = (batter, fld.pitcher, False)
            if pos in ("LF", "CF", "RF") and rnd() < 0.3:
                # outfield error: everyone takes two bases
                scored = [x for x in (bases[2], bases[1]) if x]
                bases[0], bases[1], bases[2] = None, br, bases[0]
            else:
                scored = self.force_advance(bases, br, all_move=True)
            self.score(bat, fld, scored, batter, rbi=False)
            return outs
        # ---------------- out
        self.log_ball(batter, fld.pitcher, t, d, phi, hard, pos, "out")
        self.tag(res="OUT")
        if t == GB:
            return self.ground_out(bat, fld, batter, bases, outs, pos, phi, hard, bl, pl, bname)
        outs += 1
        pl["OUTS"] += 1
        fld.outing_outs += 1
        verb = OUT_VERB[t]
        if outs < 3 and pos in ("LF", "CF", "RF") and t in (FB, LD):
            # tag-ups
            arm_f = self.R.fld(fid, pos)[2] if s.arm_effects else 0.0
            if bases[2]:
                base_p = (0.97 if hard else 0.90) if t == FB else 0.60
                p_go = base_p + 0.08 * self.speed_f(bases[2][0]) - 0.06 * arm_f
                if rnd() < p_go:
                    runner = bases[2]
                    bases[2] = None
                    if rnd() < max(0.02, 0.04 + 0.03 * arm_f - 0.02 * self.speed_f(runner[0])):
                        outs += 1
                        pl["OUTS"] += 1
                        fld.outing_outs += 1
                        self.note(f"{bname} {verb} to {pos}; {self.name(runner[0])} thrown out at home")
                        bl["AB"] += 1
                        return outs
                    bl["SF"] += 1
                    self.tag(res="SF")
                    self.note(f"{bname} hits a sacrifice fly to {pos}")
                    self.score(bat, fld, [runner], batter)
                    if bases[1] and not bases[2] and t == FB and rnd() < {"RF": 0.45, "CF": 0.35}.get(pos, 0.15):
                        bases[2], bases[1] = bases[1], None
                    return outs
            if bases[1] and not bases[2] and t == FB:
                if rnd() < {"RF": 0.45, "CF": 0.32}.get(pos, 0.14) * (1.0 if hard else 0.5):
                    bases[2], bases[1] = bases[1], None
        elif outs < 3 and t == LD and hard and (bases[0] or bases[1]) and rnd() < 0.05:
            # line-drive double off
            if bases[1]:
                bases[1] = None
            else:
                bases[0] = None
            outs += 1
            pl["OUTS"] += 1
            fld.outing_outs += 1
            verb = "lines into a double play"
            self.tag(res="DP")
        bl["AB"] += 1
        self.note(f"{bname} {verb} to {pos}")
        return outs

    def ground_out(self, bat, fld, batter, bases, outs, pos, phi, hard, bl, pl, bname) -> int:
        rnd = self.rnd
        bl["AB"] += 1

        def out(n=1):
            nonlocal outs
            outs += n
            pl["OUTS"] += n
            fld.outing_outs += n

        if bases[0] and outs < 2:
            pdp = 0.47 * (1.15 if hard else 0.9) * (1 - 0.10 * self.speed_f(batter))
            if pos == "1B":
                pdp *= 0.7
            if self.s.action_calibration:
                pdp *= min(1.3,max(.7,self.s.action_dp))
            pdp = min(max(pdp, 0.12), 0.75)
            pdp = self.context_probability('double_play',pdp,bat,outs,self.speed_f(batter),hard=hard)
            if rnd() < pdp:
                bl["GIDP"] += 1
                bases[0] = None
                out(2)
                self.tag(res="DP")
                self.note(f"{bname} grounds into a double play ({pos})")
                if outs < 3:
                    scored = []
                    if bases[2]:
                        scored.append(bases[2])
                        bases[2] = None
                    if bases[1]:
                        bases[2], bases[1] = bases[1], None
                    self.score(bat, fld, scored, batter, rbi=False)
                return outs
            if rnd() < 0.40:  # fielder's choice: lead forced runner out
                out(1)
                self.tag(res="FC")
                if bases[1] and bases[2] and bases[0]:
                    forced_out = bases[2]
                    scored = []
                    bases[2], bases[1], bases[0] = bases[1], bases[0], (batter, fld.pitcher, True)
                elif bases[1]:
                    scored = []
                    if bases[2] and outs < 3 and rnd() < 0.5:
                        scored.append(bases[2])
                        bases[2] = None
                    forced_out = bases[1]
                    bases[1] = bases[0]
                    bases[0] = (batter, fld.pitcher, True)
                else:
                    scored = []
                    if bases[2] and outs < 3 and rnd() < 0.5:
                        scored.append(bases[2])
                        bases[2] = None
                    forced_out = bases[0]
                    bases[0] = (batter, fld.pitcher, True)
                self.note(f"{bname} reaches on a fielder's choice; {self.name(forced_out[0])} forced out")
                if outs < 3:
                    self.score(bat, fld, scored, batter)
                return outs
        # batter thrown out at first
        out(1)
        self.note(f"{bname} grounds out to {pos}")
        if outs >= 3:
            return outs
        scored = []
        if bases[0]:  # forced runners advance
            if bases[1]:
                if bases[2]:
                    scored.append(bases[2])
                bases[2] = bases[1]
            bases[1] = bases[0]
            bases[0] = None
        else:
            if bases[2] and rnd() < 0.55 + 0.08 * self.speed_f(bases[2][0]):
                scored.append(bases[2])
                bases[2] = None
            if bases[1] and not bases[2] and rnd() < (0.62 if phi > 0 else 0.28):
                bases[2], bases[1] = bases[1], None
        self.score(bat, fld, scored, batter)
        return outs

    # ------------------------------------------------------------------ baserunning
    @staticmethod
    def force_advance(bases, br, all_move=False) -> list:
        """Walk-type advancement (only forced runners move unless all_move)."""
        scored = []
        if all_move:
            if bases[2]:
                scored.append(bases[2])
            bases[2], bases[1], bases[0] = bases[1], bases[0], br
            return scored
        if bases[0]:
            if bases[1]:
                if bases[2]:
                    scored.append(bases[2])
                bases[2] = bases[1]
            bases[1] = bases[0]
        bases[0] = br
        return scored

    def advance_on_hit(self, nb, bases, br, outs, of, arm, infield_hit, bat, fld):
        rnd = self.rnd
        scored, extra_outs = [], 0
        r1, r2, r3 = bases
        two_out = outs == 2
        if nb == 3:
            scored = [x for x in (r3, r2, r1) if x]
            bases[0], bases[1], bases[2] = None, None, br
            return scored, 0
        if nb == 2:
            if r3:
                scored.append(r3)
            if r2:
                scored.append(r2)
            new3 = None
            if r1:
                p = 0.35 + (0.22 if two_out else 0.0) + 0.08 * self.speed_f(r1[0]) - 0.05 * arm
                if of == "CF":
                    p += 0.05
                if rnd() < self.context_probability('advance',min(max(p * self.s.advance_aggression, 0.0), 1.0),bat,outs,self.speed_f(r1[0]),arm):
                    if rnd() < max(0.02, 0.05 + 0.02 * arm):
                        extra_outs += 1
                        self.note(f"{self.name(r1[0])} thrown out at home")
                    else:
                        scored.append(r1)
                else:
                    new3 = r1
            bases[0], bases[1], bases[2] = None, br, new3
            return scored, extra_outs
        # single
        if infield_hit:
            return self.force_advance(bases, br), 0
        if r3:
            scored.append(r3)
        new3 = None
        if r2:
            p = {"LF": 0.48, "CF": 0.58, "RF": 0.52}.get(of, 0.52) + (0.25 if two_out else 0.0)
            p += 0.07 * self.speed_f(r2[0]) - 0.05 * arm
            if rnd() < self.context_probability('advance',min(max(p * self.s.advance_aggression, 0.0), 1.0),bat,outs,self.speed_f(r2[0]),arm):
                if rnd() < max(0.02, 0.05 + 0.025 * arm - 0.015 * self.speed_f(r2[0])):
                    extra_outs += 1
                    self.note(f"{self.name(r2[0])} thrown out at home")
                else:
                    scored.append(r2)
            else:
                new3 = r2
        new2 = None
        if r1:
            if new3 is None and not extra_outs:
                p = {"LF": 0.15, "CF": 0.30, "RF": 0.42}.get(of, 0.28) + (0.06 if two_out else 0.0)
                p += 0.07 * self.speed_f(r1[0]) - 0.05 * arm
                if rnd() < self.context_probability('advance',min(max(p * self.s.advance_aggression, 0.0), 1.0),bat,outs,self.speed_f(r1[0]),arm):
                    if rnd() < max(0.01, 0.035 + 0.02 * arm):
                        extra_outs += 1
                        self.note(f"{self.name(r1[0])} thrown out at third")
                    else:
                        new3 = r1
                else:
                    new2 = r1
            else:
                new2 = r1
        bases[0], bases[1], bases[2] = br, new2, new3
        return scored, extra_outs

    # ------------------------------------------------------------------ result & decisions
    def result(self) -> dict:
        away, home = self.away, self.home
        winner = loser = None
        wp = lp = sv = None
        if not self.tied:
            winner, loser = (home, away) if home.runs > away.runs else (away, home)
            ga = self.go_ahead
            if ga and ga[0] is winner:
                wp, lp = ga[1], ga[2]
            else:
                wp, lp = winner.used[-1], loser.used[0]
            if wp == winner.starter and winner.pit_lines[wp]["OUTS"] < 15:
                relievers = [p for p in winner.used if p != winner.starter]
                if relievers:
                    wp = max(relievers, key=lambda p: winner.pit_lines[p]["OUTS"])
            if lp not in loser.pit_lines:
                lp = loser.used[-1]
            winner.pit_lines[wp]["W"] += 1
            loser.pit_lines[lp]["L"] += 1
            fin = winner.used[-1]
            if fin != wp and fin != winner.starter:
                e = winner.entry[fin]
                o = winner.pit_lines[fin]["OUTS"]
                if (e["lead"] > 0 and ((e["lead"] <= 3 and o >= 3) or (e["tying"] and o >= 1) or o >= 9)) \
                        and not e["bs"]:
                    winner.pit_lines[fin]["SV"] += 1
                    sv = fin
        for tm in (away, home):
            if tm.used:
                tm.pit_lines[tm.used[-1]]["GF"] = 1 if tm.used[-1] != tm.starter else 0
                if tm.pitcher in tm.entry and tm.entry[tm.pitcher]["exit_lead"] is None:
                    tm.entry[tm.pitcher]["exit_lead"] = self.lead_of(tm)
            for pid in tm.used[1:]:
                e = tm.entry[pid]
                if pid in (wp, lp, sv) or pid == tm.used[-1]:
                    continue
                if e["save_sit"] and not e["bs"] and (e["exit_lead"] or 0) > 0 and tm.pit_lines[pid]["OUTS"] >= 1:
                    tm.pit_lines[pid]["HLD"] += 1
        innings = len(away.line)
        return {
            "id": self.game_id, "date": self.date, "away": away.abbr, "home": home.abbr,
            "park": self.park.id if self.park else 0,
            "away_runs": away.runs, "home_runs": home.runs, "innings": innings,
            "away_hits": away.hits, "home_hits": home.hits, "away_err": away.errors, "home_err": home.errors,
            "away_lob": getattr(away, "lob", 0), "home_lob": getattr(home, "lob", 0),
            "winner": winner.abbr if winner else None, "loser": loser.abbr if loser else None,
            "tie": self.tied, "wp": wp, "lp": lp, "sv": sv,
            "away_sp": away.starter, "home_sp": home.starter,
            "line": {"away": away.line, "home": home.line},
            "bat": {"away": away.bat_lines, "home": home.bat_lines},
            "pit": {"away": away.pit_lines, "home": home.pit_lines},
            "fld_err": {"away": away.fld_errors, "home": home.fld_errors},
            "lineups": {"away": [[pid, away.pos_of.get(pid)] for pid in away.order],
                        "home": [[pid, home.pos_of.get(pid)] for pid in home.order]},
            "pbp": self.pbp, "batted_balls": self.bb_log, "events": self.events,
        }


def play_game(model: MatchupModel, park, away_abbr: str, home_abbr: str, away_cfg: dict, home_cfg: dict,
              rng: random.Random, game_id: str = "", date: str = "", log_pbp=False, log_bb=False,
              log_events=False) -> dict:
    """Convenience wrapper. *_cfg = dict(lineup, starter, bullpen, closer, setup)."""
    R, s = model.R, model.s
    away = TeamGame(away_abbr, away_cfg["lineup"], away_cfg["starter"], away_cfg["bullpen"],
                    away_cfg.get("closer"), away_cfg.get("setup", []), R, s, rng)
    home = TeamGame(home_abbr, home_cfg["lineup"], home_cfg["starter"], home_cfg["bullpen"],
                    home_cfg.get("closer"), home_cfg.get("setup", []), R, s, rng)
    g = Game(model, park, away, home, rng, game_id, date, log_pbp, log_bb, log_events)
    return g.play()

"""Seasons, suites and single games built on top of :mod:`bbsim.engine.game`."""
from __future__ import annotations

import datetime as dt
import random
from collections import defaultdict
from typing import Callable, Optional

from ..model.league import League
from ..model.park import NEUTRAL_PARK_ID
from .game import Game, TeamGame
from .matchup import MatchupModel
from .ratings import Ratings
from .settings import SimSettings

Progress = Optional[Callable[[int, int], None]]
Cancel = Optional[Callable[[], bool]]


def day_number(date: str) -> int:
    try:
        return dt.date.fromisoformat(date[:10]).toordinal()
    except Exception:
        return 0


# --------------------------------------------------------------------------- team state
class TeamState:
    """Persistent per-team state across a season (rotation turn, pitcher usage)."""

    def __init__(self):
        self.rot_idx = 0
        self.last_start = {}
        self.usage = defaultdict(list)  # pid -> [(day, pitches)]
        self.games = 0
        self.starts = defaultdict(int)
        self.pitch_starts = defaultdict(int)
        self.pitch_bf = defaultdict(float)
        self.injured_until = {}
        self.availability_day = None
        self.availability_cache_key = None
        self.availability_cache = None
        self.injury_events = 0
        self.emergency_uses = 0


def pick_starter(team, lg: League, R: Ratings, s: SimSettings, state: Optional[TeamState], day: int,
                 override: Optional[int] = None) -> int:
    if override:
        return override
    rot = [p for p in team.rotation if p in lg.players]
    if not rot:
        pitchers = [p for p in team.roster if p in lg.players and lg.players[p].pos in ("P", "TWP")]
        pitchers = pitchers or [p for p in team.roster if p in lg.players]
        rot = sorted(pitchers, key=lambda p: -R.pit(p).stamina)[:5]
    if state is None:
        return rot[0]
    if s.projected_playing_time:
        # Additional healthy swingmen with projected starts can share the rotation.
        pool=list(dict.fromkeys(rot+[pid for pid in team.roster if pid in lg.players
            and lg.players[pid].is_pitcher and lg.players[pid].proj.get("pit",{}).get("GS",0)>=5]))
        ready=[pid for pid in pool if day-state.last_start.get(pid,-1000000)>=5
               and sum(n for d,n in state.usage.get(pid,[]) if day-d<=2)<30]
        if ready:
            def priority(pid):
                q=lg.players[pid].proj.get("pit",{})
                target=min(32.,max(1.,q.get("GS",26 if pid in rot else 6)))
                due=(state.games+1)*target/162.-state.pitch_starts.get(pid,0)
                return (due, day-state.last_start.get(pid,-1000000), -pid)
            return max(ready,key=priority)
    if not s.bullpen_fatigue:
        pid = rot[state.rot_idx % len(rot)]
        state.rot_idx += 1
        return pid
    best, best_rest = None, -1
    for k in range(len(rot)):
        i = (state.rot_idx + k) % len(rot)
        pid = rot[i]
        rest = day - state.last_start.get(pid, -99)
        recent_relief = sum(np_ for d, np_ in state.usage.get(pid, []) if day - d <= 2)
        if rest >= 5 and recent_relief < 30:
            state.rot_idx = i + 1
            return pid
        if rest > best_rest:
            best, best_rest = pid, rest
    state.rot_idx += 1
    return best


def available_bullpen(team, lg: League, s: SimSettings, state: Optional[TeamState], day: int, starter: int):
    rot = set(team.rotation)
    pen = [p for p in team.bullpen if p in lg.players and p != starter and p not in rot]
    if len(pen) < 4:  # thin staff: allow other pitchers
        pen += [p for p in team.roster if p in lg.players and lg.players[p].pos in ("P", "TWP")
                and p not in pen and p != starter and p not in rot]
    closer = team.closer if team.closer in lg.players and team.closer != starter else None
    setup = [p for p in team.setup if p in pen]
    if state is not None and s.projected_playing_time:
        def priority(pid):
            target=lg.players[pid].proj.get("pit",{}).get("BF",0)
            if target<=0:return 0.
            return (state.games+1)*target/162.-state.pitch_bf.get(pid,0)
        pen.sort(key=priority,reverse=True)
    if state is None or not s.bullpen_fatigue:
        return pen, closer, setup

    def ok(pid):
        use = state.usage.get(pid, [])
        y = sum(np_ for d, np_ in use if d == day - 1)
        last3 = {d for d, _ in use if day - 3 <= d < day}
        b2b = (day - 1) in last3 and (day - 2) in last3
        if y > 30 or b2b or len(last3) >= 3:
            return False
        if sum(np_ for d, np_ in use if day - 4 <= d < day) > 70:
            return False
        return True

    pen2 = [p for p in pen if ok(p)]
    if len(pen2) < 2:
        pen2 = pen[:]  # emergency: everyone available
    closer = closer if (closer is not None and ok(closer)) else None
    setup = [p for p in setup if p in pen2]
    return pen2, closer, setup


def make_lineup(team, lg: League, vs_hand: str, s: SimSettings, rng: Optional[random.Random], rest: bool) -> list:
    base = team.lineup_L if (vs_hand == "L" and s.platoon_lineups and team.lineup_L) else team.lineup_R
    if not base:
        base = team.lineup_L or []
    lineup = [list(e) for e in base if e[0] in lg.players]
    if len(lineup) < 9:
        from ..model.depth import build_lineup
        lineup = build_lineup(team, lg, vs_hand)
    if rest and rng is not None and s.rest_day_prob > 0:
        used = {pid for pid, _ in lineup}
        bench = [p for p in team.roster if p in lg.players and lg.players[p].pos not in ("P",) and p not in used]
        for slot in lineup:
            pid, pos = slot
            prob = s.rest_day_prob * (1.8 if pos == "C" else 1.0)
            if bench and rng.random() < prob:
                cands = [b for b in bench if pos == "DH" or (lg.players[b].fielding.get(pos, {}).get("inn", 0) >= 20)]
                if cands:
                    sub = max(cands, key=lambda b: lg.players[b].pa)
                    slot[0] = sub
                    bench.remove(sub)
    return [tuple(e) for e in lineup]


def team_config(team, lg, R, s, state, day, rng, opp_hand: str, starter: int, rest: bool) -> dict:
    pen, closer, setup = available_bullpen(team, lg, s, state, day, starter)
    return {"lineup": make_lineup(team, lg, opp_hand, s, rng, rest), "starter": starter, "bullpen": pen,
            "closer": closer, "setup": setup}


def record_usage(state: Optional[TeamState], game_side_pit: dict, starter: int, day: int):
    if state is None:
        return
    for pid, line in game_side_pit.items():
        state.usage[pid].append((day, line.get("NP", 0)))
        state.pitch_bf[pid]+=line.get("BF",0)
        if len(state.usage[pid]) > 8:
            state.usage[pid] = state.usage[pid][-8:]
    state.last_start[starter] = day
    state.pitch_starts[starter]+=1


# --------------------------------------------------------------------------- core runner
class Simulator:
    """Holds league + settings + ratings + matchup cache for a batch of games."""

    def __init__(self, league: League, settings: SimSettings, seed: Optional[int] = None):
        self.lg = league
        self.s = settings
        self.seed = seed if seed is not None else random.randrange(1 << 30)
        self.rng = random.Random(self.seed)
        self.R = Ratings(league, settings, seed=self.seed + 1)
        self.M = MatchupModel(self.R)

    def park(self, park_id):
        if park_id is None:
            return None
        return self.lg.parks.get(park_id) or self.lg.parks.get(NEUTRAL_PARK_ID)

    def play(self, away: str, home: str, park_id=None, day: int = 0, date: str = "", states: Optional[dict] = None,
             away_sp: Optional[int] = None, home_sp: Optional[int] = None, rest: bool = False, game_id: str = "",
             log_pbp: Optional[bool] = None, log_bb: Optional[bool] = None, log_events: bool = False,
             deployment: Optional[dict] = None) -> dict:
        lg, R, s, rng = self.lg, self.R, self.s, self.rng
        ta, th = lg.teams[away], lg.teams[home]
        st_a = states.get(away) if states else None
        st_h = states.get(home) if states else None
        if deployment is not None and s.historical_deployment:
            from ..data.deployment import validate_deployment
            validate_deployment(deployment, lg)
        else:
            deployment = None
        if deployment is None and s.stochastic_availability and rest:
            from .availability import availability_team
            ta = availability_team(ta,lg,st_a,day,rng,s)
            th = availability_team(th,lg,st_h,day,rng,s)
        sp_a = pick_starter(ta, lg, R, s, st_a, day, deployment["away"]["starter"] if deployment else away_sp)
        sp_h = pick_starter(th, lg, R, s, st_h, day, deployment["home"]["starter"] if deployment else home_sp)
        hand_a = R.pit(sp_a).throws
        hand_h = R.pit(sp_h).throws
        if deployment:
            def historical_config(side, team):
                d = deployment[side]
                from ..model.depth import pitcher_value
                pool = sorted(set(d["bullpen"]), key=lambda pid: (-pitcher_value(lg.players[pid],lg.lg),pid))
                # Respect game-specific availability, but do not force actual relief order.
                closer = team.closer if team.closer in pool else None
                setup = [pid for pid in team.setup if pid in pool]
                if closer is None:
                    closer = max(pool, key=lambda pid: lg.players[pid].pitching.get("all",{}).get("SV",0))
                    if lg.players[closer].pitching.get("all",{}).get("SV",0) < 5:
                        closer = None
                if not setup:
                    setup = [pid for pid in pool if pid != closer][:2]
                return {"lineup": d["lineup"], "bullpen": pool, "closer": closer, "setup": setup}
            cfg_a = historical_config("away", ta)
            cfg_h = historical_config("home", th)
        else:
            cfg_a = team_config(ta, lg, R, s, st_a, day, rng, hand_h, sp_a, rest)
            cfg_h = team_config(th, lg, R, s, st_h, day, rng, hand_a, sp_h, rest)
        if deployment is None and rest and s.projected_playing_time:
            from .availability import allocate_lineup
            if s.quota_playing_time:
                from .deployment_v2 import quota_lineup
                allocate_lineup = quota_lineup
            cfg_a["lineup"] = allocate_lineup(cfg_a["lineup"],ta,lg,st_a,rng,hand_h)
            cfg_h["lineup"] = allocate_lineup(cfg_h["lineup"],th,lg,st_h,rng,hand_a)
        if park_id is None:
            park_id = th.venue_id
        park = self.park(park_id)
        A = TeamGame(away, cfg_a["lineup"], sp_a, cfg_a["bullpen"], cfg_a["closer"], cfg_a["setup"], R, s, rng)
        H = TeamGame(home, cfg_h["lineup"], sp_h, cfg_h["bullpen"], cfg_h["closer"], cfg_h["setup"], R, s, rng)
        g = Game(self.M, park, A, H, rng, game_id, date,
                 s.log_pbp if log_pbp is None else log_pbp, s.log_batted_balls if log_bb is None else log_bb,
                 log_events)
        res = g.play()
        record_usage(st_a, res["pit"]["away"], sp_a, day)
        record_usage(st_h, res["pit"]["home"], sp_h, day)
        if rest and s.projected_playing_time:
            from .availability import record_starts
            record_starts(st_a,cfg_a["lineup"])
            record_starts(st_h,cfg_h["lineup"])
        return res


# --------------------------------------------------------------------------- schedules
def generate_schedule(lg: League, rng: random.Random, games_per_team: int = 162, start: str = "2027-03-26",
                      teams: Optional[list] = None) -> list:
    """Balanced schedule of 3-game series; each team plays at most one game per day."""
    teams = teams or sorted(lg.teams)
    n = len(teams)
    if n < 2:
        return []
    per_pair = games_per_team / (n - 1)
    series = []
    for i in range(n):
        for j in range(i + 1, n):
            g = int(round(per_pair + rng.uniform(-0.5, 0.5)))
            a, b = teams[i], teams[j]
            # same division plays more often when divisions are present
            if lg.teams[a].division and lg.teams[a].division == lg.teams[b].division and n >= 20:
                g = 13
            elif lg.teams[a].league and lg.teams[a].league == lg.teams[b].league and n >= 20:
                g = 6 if rng.random() < 0.6 else 7
            elif n >= 20:
                g = 3 if rng.random() < 0.93 else 4
            home_first = rng.random() < 0.5
            while g > 0:
                k = min(3, g) if g != 4 else 2
                h, aw = (a, b) if home_first else (b, a)
                series.append((h, aw, k))
                home_first = not home_first
                g -= k
    rng.shuffle(series)
    next_day = {t: 0 for t in teams}
    games = []
    base = dt.date.fromisoformat(start)
    for h, aw, k in series:
        d0 = max(next_day[h], next_day[aw])
        for g in range(k):
            games.append({"date": (base + dt.timedelta(days=d0 + g)).isoformat(), "away": aw, "home": h,
                          "park": lg.teams[h].venue_id})
        gap = 1 if rng.random() < 0.15 else 0
        next_day[h] = next_day[aw] = d0 + k + gap
    games.sort(key=lambda r: r["date"])
    return games


# --------------------------------------------------------------------------- aggregations
def add_lines(acc: dict, lines: dict, team: str, team_of: dict):
    for pid, line in lines.items():
        a = acc.get(pid)
        if a is None:
            acc[pid] = dict(line)
        else:
            for k, v in line.items():
                a[k] += v
        team_of[pid] = team


def summary_row(res: dict, extra: dict) -> dict:
    row = {k: res[k] for k in ("id", "date", "away", "home", "park", "away_runs", "home_runs", "innings",
                               "away_hits", "home_hits", "away_err", "home_err", "winner", "tie", "wp", "lp",
                               "sv", "away_sp", "home_sp")}
    row.update(extra)
    return row


def standings_from_games(games: list, lg: League) -> dict:
    st = {abbr: {"W": 0, "L": 0, "T": 0, "RS": 0, "RA": 0} for abbr in lg.teams}
    for g in games:
        a, h = g["away"], g["home"]
        st.setdefault(a, {"W": 0, "L": 0, "T": 0, "RS": 0, "RA": 0})
        st.setdefault(h, {"W": 0, "L": 0, "T": 0, "RS": 0, "RA": 0})
        st[a]["RS"] += g["away_runs"]
        st[a]["RA"] += g["home_runs"]
        st[h]["RS"] += g["home_runs"]
        st[h]["RA"] += g["away_runs"]
        if g["tie"]:
            st[a]["T"] += 1
            st[h]["T"] += 1
        elif g["winner"] == h:
            st[h]["W"] += 1
            st[a]["L"] += 1
        else:
            st[a]["W"] += 1
            st[h]["L"] += 1
    return st


def playoff_flags(st: dict, lg: League, rng: random.Random, per_league: int = 6) -> dict:
    """Current MLB format: 3 division winners + 3 wild cards per league; top-2 division winners get byes."""
    flags = {abbr: {"div": 0, "playoff": 0, "bye": 0, "best": 0} for abbr in st}
    tiebreak = {a: rng.random() for a in sorted(st)}   # one coin per team, so every ranking agrees
    key = lambda a: (st[a]["W"] - st[a]["L"], tiebreak[a])  # noqa: E731
    played = [a for a in st if st[a]["W"] + st[a]["L"] > 0]
    if not played:
        return flags
    best = max(played, key=key)
    flags[best]["best"] = 1
    leagues = defaultdict(list)
    for a in played:
        leagues[lg.teams[a].league if a in lg.teams else ""].append(a)
    for lname, tms in leagues.items():
        divs = defaultdict(list)
        for a in tms:
            divs[lg.teams[a].division if a in lg.teams else ""].append(a)
        winners = []
        if len(divs) > 1 and all(divs):
            for dname, dts in divs.items():
                w = max(dts, key=key)
                winners.append(w)
                flags[w]["div"] = 1
        winners.sort(key=key, reverse=True)
        for w in winners[:2]:
            flags[w]["bye"] = 1
        rest = sorted([a for a in tms if a not in winners], key=key, reverse=True)
        n_wc = max(per_league - len(winners), 0)
        for a in winners + rest[:n_wc]:
            flags[a]["playoff"] = 1
    return flags


# --------------------------------------------------------------------------- top-level modes
def simulate_season(league: League, settings: SimSettings, seed: Optional[int] = None,
                    schedule: Optional[list] = None, keep_lines: bool = False, progress: Progress = None,
                    cancel: Cancel = None, rep: int = 0) -> dict:
    sim = Simulator(league, settings, seed)
    sched = schedule if schedule else (league.schedule or generate_schedule(league, sim.rng))
    sched = [g for g in sched if g["away"] in league.teams and g["home"] in league.teams]
    states = {abbr: TeamState() for abbr in league.teams}
    games, bat_tot, pit_tot, team_of = [], {}, {}, {}
    fld_err = defaultdict(int)
    lines = {"bat": [], "pit": []}
    pbp, bbs = [], []
    n = len(sched)
    # Keep club accounting independent of the player's most recent team.
    club_bat, club_pit = {}, {}
    moves = []
    if settings.scenario_transactions:
        if settings.historical_deployment and any(g.get("deployment") for g in sched):
            raise ValueError("Do not mix hypothetical transactions and realized historical deployments")
        moves = sorted(league.meta.get("scenario_moves", []), key=lambda m:m["date"])
        dates = [g.get("date","") for g in sched]
        if dates != sorted(dates) or any(not d for d in dates):
            raise ValueError("Roster scenarios require a chronological dated schedule")
        from datetime import date
        for m in moves: date.fromisoformat(m["date"])
    mi = 0
    for i, g in enumerate(sched):
        if cancel and cancel():
            break
        day = day_number(g.get("date", "")) or i
        while mi < len(moves) and moves[mi]["date"] <= g.get("date",""):
            from .deployment_v2 import apply_scenario_moves
            when = moves[mi]["date"]; batch=[]
            while mi < len(moves) and moves[mi]["date"] == when:
                batch.append(moves[mi]);mi+=1
            work,affected = apply_scenario_moves(sim.lg,batch)
            # Keep frozen ratings and RNG; only roster selection changes.
            # Carry pitching fatigue and injury state with a transferred player.
            for m in batch:
                a,b,pid=m.get("from"),m.get("to"),int(m["pid"])
                if a in states and b in states:
                    for key in ("usage","last_start","injured_until","pitch_starts","pitch_bf","starts"):
                        old,new=getattr(states[a],key),getattr(states[b],key)
                        if pid in old:new[pid]=old.pop(pid)
            sim.lg=work
            for abbr in affected:
                states[abbr].availability_cache_key=None
        gid = f"R{rep}-G{i + 1}"
        res = sim.play(g["away"], g["home"], g.get("park"), day, g.get("date", ""), states, rest=True, game_id=gid, deployment=g.get("deployment"))
        games.append(summary_row(res, {"rep": rep, "game": i + 1}))
        _collect(res, bat_tot, pit_tot, team_of, fld_err, lines if keep_lines else None, rep, i + 1)
        for side in ("away","home"):
            abbr=res[side]
            for kind,acc in (("bat",club_bat),("pit",club_pit)):
                row=acc.setdefault(abbr,defaultdict(float))
                for counts in res[kind][side].values():
                    for k,v in counts.items():row[k]+=v
        if res["pbp"]:
            pbp.append((gid, res["away"], res["home"], res["pbp"]))
        if res["batted_balls"]:
            bbs.extend(res["batted_balls"])
        if progress and (i % 25 == 0 or i == n - 1):
            progress(i + 1, n)
    st = standings_from_games(games, league)
    flags = playoff_flags(st, league, sim.rng)
    for abbr,row in st.items():
        if club_bat.get(abbr,{}).get("R",0)!=row["RS"] or club_pit.get(abbr,{}).get("R",0)!=row["RA"]:
            raise RuntimeError(f"Club run accounting failed: {abbr}")
    return {"mode": "season", "rep": rep, "seed": sim.seed, "games": games, "bat": bat_tot, "pit": pit_tot,
            "team_of": team_of, "fld_err": dict(fld_err), "standings": st, "flags": flags,
            "club_bat": {k:dict(v) for k,v in club_bat.items()},
            "club_pit": {k:dict(v) for k,v in club_pit.items()}, "scenario_moves_applied":mi,
            "availability": {"injuries": sum(v.injury_events for v in states.values()),
                             "emergency_uses": sum(v.emergency_uses for v in states.values())},
            "lines": lines if keep_lines else None, "pbp": pbp, "batted_balls": bbs}


def simulate_suite(league: League, settings: SimSettings, items: list, seed: Optional[int] = None,
                   keep_lines: bool = True, progress: Progress = None, cancel: Cancel = None, rep: int = 0,
                   keep_last: bool = True) -> dict:
    """items: [{"away","home","games","park"(opt id),"away_sp"(opt),"home_sp"(opt),"label"(opt)}]."""
    sim = Simulator(league, settings, seed)
    states = {abbr: TeamState() for abbr in league.teams}
    games, bat_tot, pit_tot, team_of = [], {}, {}, {}
    fld_err = defaultdict(int)
    lines = {"bat": [], "pit": []}
    pbp, bbs = [], []
    last = None
    total = sum(int(it.get("games", 1)) for it in items)
    done = 0
    for k, it in enumerate(items):
        for j in range(int(it.get("games", 1))):
            if cancel and cancel():
                break
            done += 1
            gid = f"R{rep}-S{k + 1}-G{j + 1}"
            # no fatigue in suites: each game uses full rest, but the rotation turns over
            res = sim.play(it["away"], it["home"], it.get("park"), day=done * 6, states=states,
                           away_sp=it.get("away_sp"), home_sp=it.get("home_sp"), rest=False, game_id=gid)
            games.append(summary_row(res, {"rep": rep, "game": done, "item": k + 1,
                                           "label": it.get("label") or f"{it['away']} @ {it['home']}"}))
            _collect(res, bat_tot, pit_tot, team_of, fld_err, lines if keep_lines else None, rep, done)
            if res["pbp"]:
                pbp.append((gid, res["away"], res["home"], res["pbp"]))
            if res["batted_balls"]:
                bbs.extend(res["batted_balls"])
            if keep_last:
                last = res
            if progress and (done % 10 == 0 or done == total):
                progress(done, total)
    st = standings_from_games(games, league)
    return {"mode": "suite", "rep": rep, "seed": sim.seed, "games": games, "bat": bat_tot, "pit": pit_tot,
            "team_of": team_of, "fld_err": dict(fld_err), "standings": st, "flags": {},
            "lines": lines if keep_lines else None, "pbp": pbp, "batted_balls": bbs, "last_game": last}


def simulate_game(league: League, settings: SimSettings, away: str, home: str, park_id=None,
                  away_sp: Optional[int] = None, home_sp: Optional[int] = None, seed: Optional[int] = None,
                  log_pbp: bool = True, log_bb: bool = True, log_events: bool = True) -> dict:
    sim = Simulator(league, settings, seed)
    return sim.play(away, home, park_id, away_sp=away_sp, home_sp=home_sp, game_id="G1",
                    log_pbp=log_pbp, log_bb=log_bb, log_events=log_events)


def _collect(res, bat_tot, pit_tot, team_of, fld_err, lines, rep, gno):
    for side in ("away", "home"):
        abbr = res[side]
        add_lines(bat_tot, res["bat"][side], abbr, team_of)
        add_lines(pit_tot, res["pit"][side], abbr, team_of)
        for pid, e in res["fld_err"][side].items():
            fld_err[pid] += e
        if lines is not None:
            for pid, ln in res["bat"][side].items():
                lines["bat"].append({"rep": rep, "game": gno, "id": res["id"], "team": abbr, "pid": pid, **ln})
            for pid, ln in res["pit"][side].items():
                lines["pit"].append({"rep": rep, "game": gno, "id": res["id"], "team": abbr, "pid": pid, **ln})

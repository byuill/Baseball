"""Optional quota-based lineup planning and explicit season roster scenarios."""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from ..model.depth import fielding_value, batter_value, build_depth, validate_team
from .availability import projected_games_or_default

def target_starts(players, games=162):
    """Water-fill projected starts to exactly nine lineup slots per game."""
    if len(players)<9: raise ValueError("At least nine eligible hitters required")
    weights={p.id:max(1.,projected_games_or_default(p)) for p in players}
    left=9.*games; out={}; remaining=dict(weights)
    while remaining:
        total=sum(remaining.values())
        full=[pid for pid,w in remaining.items() if left*w/total>=games]
        if not full:
            out.update({pid:left*w/total for pid,w in remaining.items()});break
        for pid in full:
            out[pid]=float(games);left-=games;del remaining[pid]
    return out

def quota_lineup(lineup,team,lg,state,rng,hand):
    """Use exposure deficits and position feasibility; preserve nine unique hitters."""
    if state is None:return lineup
    ids=set(pid for pid,_ in lineup)
    players=[lg.players[pid] for pid in team.roster if not lg.players[pid].is_pitcher or pid in ids]
    targets=target_starts(players)
    # A small value for batting skill avoids sacrificing every close matchup
    # merely to match a noisy projected playing-time target.
    out=list(lineup); used=set(ids)
    def value(pid,pos):
        p=lg.players[pid]
        due=(state.games+1)*targets.get(pid,0)/162-state.starts.get(pid,0)
        return 3*due + .04*batter_value(p,lg.lg,hand)+.08*fielding_value(p,pos)
    for i,(pid,pos) in enumerate(out):
        candidates=[p.id for p in players if p.id not in used and
                    (pos=="DH" or fielding_value(p,pos)>=-20)]
        if not candidates:continue
        q=max(candidates,key=lambda q:(value(q,pos),-q))
        if value(q,pos)>value(pid,pos)+.5:
            out[i]=(q,pos);used.remove(pid);used.add(q)
    return out

def apply_scenario_moves(lg,moves):
    """Atomic batch of user-declared moves (not actual future transactions)."""
    from ..data.build import select_active
    work=deepcopy(lg);affected=set();seen=set()
    for m in moves:
        pid=int(m["pid"]);a=m.get("from");b=m.get("to")
        if pid in seen or pid not in work.players or a==b or work.team_of(pid)!=a:
            raise ValueError("Invalid, duplicate or inconsistent roster move")
        if any(t is not None and t not in work.teams for t in (a,b)):
            raise ValueError("Unknown team")
        seen.add(pid);work.move_player(pid,b,active=False)
        affected.update(t for t in (a,b) if t is not None)
    for abbr in affected:
        t=work.teams[abbr];ids=list(dict.fromkeys(t.roster+t.reserves))
        t.roster=select_active(work,ids);t.reserves=[pid for pid in ids if pid not in t.roster]
        build_depth(t,work)
        err=validate_team(t,work)
        if err:raise ValueError(f"{abbr}: {err}")
    return work,affected

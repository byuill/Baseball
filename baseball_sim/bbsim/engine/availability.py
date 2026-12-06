"""Opt-in stochastic availability and projected playing-time allocation.

Team state is local to a simulated season. Never mutate the input League.
Injury parameters are scenario assumptions, not medically calibrated forecasts.
"""
from __future__ import annotations
from copy import deepcopy
from ..model.depth import build_depth, fielding_value, batter_value
from ..model.constants import LINEUP_POS

def projected_games(p):
    q=p.proj.get("bat",{})
    if q.get("G",0)>0: return min(162.,max(0.,q["G"]))
    if q.get("PA",0)>0: return min(162.,q["PA"]/4.)
    return None

def availability_team(team,lg,state,day,rng,s):
    if state is None or not s.stochastic_availability: return team
    ids=list(dict.fromkeys(team.roster+team.reserves))
    if state.availability_day!=day:
        state.availability_day=day
        for pid in ids:
            if state.injured_until.get(pid,-1)>day: continue
            p=lg.players[pid]
            age=p.age if isinstance(p.age,(int,float)) else 29
            mult=1+max(0,min(age-30,12))*.04
            if rng.random()<s.injury_daily_prob*mult*(1.35 if p.is_pitcher else 1.):
                duration=min(90,max(3,round(rng.expovariate(1/max(s.injury_mean_days,1)))))
                state.injured_until[pid]=day+duration
                state.injury_events+=1
    active=[pid for pid in team.roster if state.injured_until.get(pid,-1)<=day]
    healthy=[pid for pid in team.reserves if state.injured_until.get(pid,-1)<=day]
    # Replace absent players with healthy same-role reserves. Preserve active
    # count and never borrow from another club. If thin, emergency availability
    # is explicitly counted rather than crashing or creating fictional players.
    for pid in team.roster:
        if pid in active: continue
        p=lg.players[pid]
        candidates=[q for q in healthy if lg.players[q].is_pitcher==p.is_pitcher]
        if candidates:
            def rank(q):
                a=lg.players[q]
                if p.is_pitcher:return (a.proj.get("pit",{}).get("BF",a.bf),-q)
                return (fielding_value(a,p.pos)+projected_games_or_default(a)*.12,-q)
            q=max(candidates,key=rank);active.append(q);healthy.remove(q)
        else:
            active.append(pid);state.emergency_uses+=1
    key=tuple(active)
    if key==tuple(team.roster):return team
    if state.availability_cache_key!=key:
        temp=deepcopy(team);temp.roster=active;temp.reserves=healthy
        build_depth(temp,lg)
        state.availability_cache_key=key;state.availability_cache=temp
    return state.availability_cache

def projected_games_or_default(p):
    g=projected_games(p)
    return g if g is not None else min(150.,max(20.,p.pa/8.))

def allocate_lineup(lineup,team,lg,state,rng,hand):
    """Choose position-capable substitutes using season-to-date start deficits.

    The target is a soft games-started proxy, not a hard quota. Starting lineups
    may differ from user custom depth charts only if this mode is enabled.
    """
    if state is None: return lineup
    used={pid for pid,_ in lineup}
    bench=[pid for pid in team.roster if pid not in used and not lg.players[pid].is_pitcher]
    out=list(lineup)
    for i,(pid,pos) in enumerate(out):
        p=lg.players[pid]
        target=projected_games(p)
        if target is None:continue
        # Projected games include pinch-hit appearances; cap desired starts.
        target=min(157.,target*.96)
        pace=(state.games+1)*target/162.
        deficit=pace-state.starts.get(pid,0)
        # Regulars above pace are more likely to sit; never bench without a
        # defensively credible substitute.
        prob=min(.85,max(.02,1-target/162.+.10*(-deficit)))
        if rng.random()>=prob: continue
        options=[]
        for q in bench:
            a=lg.players[q];g=projected_games_or_default(a)
            field=fielding_value(a,pos)
            if pos!="DH" and field<-22:continue
            due=(state.games+1)*min(157.,g*.96)/162.-state.starts.get(q,0)
            options.append((q,1+max(0.,due),field,batter_value(a,lg.lg,hand)))
        if not options:continue
        # Weighted random choice reduces deterministic concentration on a single backup.
        weights=[d*max(.05,1+(f+v)/80.) for _,d,f,v in options]
        q=rng.choices([x[0] for x in options],weights=weights,k=1)[0]
        out[i]=(q,pos);bench.remove(q);bench.append(pid)
    return out

def record_starts(state,lineup):
    if state is None:return
    state.games+=1
    for pid,_ in lineup:state.starts[pid]+=1

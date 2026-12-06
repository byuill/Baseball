"""Regression coverage for optional predictive accuracy upgrades."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from bbsim.data.synthetic import synthetic_league
from bbsim.data.ensemble import fit_weights, blend_lines, fit_archive
from bbsim.engine.deployment_v2 import target_starts, quota_lineup, apply_scenario_moves
from bbsim.engine.context_model import fit_rows, correction, attach, FEATURES
from bbsim.engine.bayes_search import propose, search
from bbsim.engine.rolling_benchmark import block_interval, benchmark
from bbsim.engine.score_calibration import CENTER, LOW, HIGH, Sample, ACTION_KEYS
from bbsim.engine.season import TeamState, simulate_season
from bbsim.engine.settings import SimSettings

def test_quota_budget_and_unique_lineup():
    lg=synthetic_league(4,seed=6);t=next(iter(lg.teams.values()))
    ids={pid for pid,_ in t.lineup_R}
    players=[lg.players[pid] for pid in t.roster if not lg.players[pid].is_pitcher or pid in ids]
    targets=target_starts(players)
    assert sum(targets.values())==pytest.approx(9*162)
    assert all(0<=x<=162 for x in targets.values())
    state=TeamState();state.games=100
    for pid in ids:state.starts[pid]=100
    import random
    lu=quota_lineup(t.lineup_R,t,lg,state,random.Random(1),"R")
    assert len({pid for pid,_ in lu})==9
    assert [pos for _,pos in lu]==[pos for _,pos in t.lineup_R]

def test_scenario_atomic_and_club_accounting():
    lg=synthetic_league(4,seed=4);a,b=list(lg.teams)[:2]
    x=lg.teams[a].lineup_R[0][0];y=lg.teams[b].lineup_R[0][0]
    moves=[{"pid":x,"from":a,"to":b},{"pid":y,"from":b,"to":a}]
    work,affected=apply_scenario_moves(lg,moves)
    assert affected=={a,b} and work.team_of(x)==b and lg.team_of(x)==a
    with pytest.raises(ValueError):apply_scenario_moves(lg,moves+[moves[0]])
    lg.meta["scenario_moves"]=[dict(m,date="2026-04-02") for m in moves]
    sched=[{"date":f"2026-04-{i:02d}","away":a,"home":b} for i in range(1,4)]
    s=SimSettings(scenario_transactions=True,projected_playing_time=True,quota_playing_time=True)
    r=simulate_season(lg,s,seed=123,schedule=sched)
    assert r["scenario_moves_applied"]==2 and lg.team_of(x)==a
    for team,st in r["standings"].items():
        assert r["club_bat"].get(team,{}).get("R",0)==st["RS"]
        assert r["club_pit"].get(team,{}).get("R",0)==st["RA"]

def test_ensemble_nonnegative_weights_and_counts():
    rng=np.random.default_rng(2);y=rng.uniform(.1,.3,300)
    X=np.column_stack((y,y+.15))
    w=fit_weights(X,y,np.ones(300))
    assert np.all(w>=0) and w.sum()==pytest.approx(1) and w[0]>w[1]
    rows=[dict(year=year,kind="bat",pid=i,outcome="K",exposure=100,observed=.2,a=.2,b=.4)
          for year in (2022,2023,2024) for i in range(100)]
    report=fit_archive(rows,["a","b"],2024)
    assert report["models"]["bat/K"]["accepted"]
    line={"PA":500,"AB":450,"H":120,"HR":20,"K":100,"BB":45,"HBP":5,"2B":25,"3B":3}
    row=blend_lines({"a":line,"b":dict(line,K=150)}, "bat",report)
    assert row["H"]==pytest.approx(sum(row[k] for k in ("1B","2B","3B","HR")))
    assert 0<row["K"]<row["PA"]

def test_context_chronological_fit_and_bounds():
    rows=[]
    for year in (2022,2023,2024):
        for i in range(400):
            rows.append(dict(year=year,action="steal_success",baseline=.5,success=int(i%4!=0),
                             outs=0,inning=1,margin=0,speed=0,arm=0,hard=0))
    r=fit_rows(rows,2024)
    assert r["models"]["steal_success"]["accepted"]
    assert .5<correction(r,"steal_success",.5)<.7
    assert correction(r,"advance",.4)==.4
    lg=synthetic_league(4,seed=5);lg.season=2026
    attach(lg,r)
    a,b=list(lg.teams)[:2]
    sched=[{"date":"2026-04-01","away":a,"home":b}]
    game=simulate_season(lg,SimSettings(contextual_actions=True),seed=4,schedule=sched)
    assert len(game["games"])==1
    with pytest.raises(ValueError):attach(lg,dict(r,through=2026))

def test_gp_search_and_replication():
    rng=np.random.default_rng(3);pts=rng.uniform(LOW,HIGH,(8,len(CENTER)))
    q=propose(pts, np.sum((pts-CENTER)**2,axis=1),rng,LOW,HIGH)
    assert np.all(q>=LOW) and np.all(q<=HIGH)
    calls=[]
    def evaluate(train,x,reps,cancelled):
        calls.append(reps);return {"mean":{"loss":float(np.sum((x-CENTER)**2))}}
    pts,results,best,reps=search([],24,2,9,lambda *a:None,lambda:False,evaluate,CENTER,LOW,HIGH)
    assert best==0 and reps==4 and max(calls)==4

def test_rolling_benchmark_real_engine():
    lg=synthetic_league(4,seed=5);a,b=list(lg.teams)[:2]
    sched=[{"date":f"2026-04-{i:02d}","away":a,"home":b} for i in range(1,10)]
    sample=Sample(lg,2026,sched,np.array([[3,4]]*len(sched)),dict(zip(ACTION_KEYS,[.22,.08,.03,.29,1.5,.14,.7,.2,.65])))
    r=benchmark(sample,reps=2)
    assert r["games"]==9 and "RS" in r["results"]["candidate"]["clubs"]
    assert block_interval(np.zeros(9),[g["date"] for g in sched])==[0.,0.]

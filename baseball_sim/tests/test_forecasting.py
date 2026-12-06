from copy import deepcopy
from pathlib import Path
import hashlib
import json
import random
import numpy as np
import pytest
from bbsim.data.forecast import age_in, pooled, train, make_line, OUTCOMES
from bbsim.data.preseason import apply_archive, apply_known_moves
from bbsim.data.synthetic import synthetic_league
from bbsim.engine.availability import availability_team, allocate_lineup, record_starts
from bbsim.engine.season import TeamState, simulate_season
from bbsim.engine.settings import SimSettings

def history():
    h={}
    for y in range(2017,2027):
        if y==2020:continue
        h[y]={}
        for pid in range(120):
            k=50+pid%30+(y-2017)
            h[y][pid]={"PA":400,"AB":360,"K":k,"BB":35,"HBP":5,"HR":12,
                "H":105,"SF":0,"2B":20,"3B":3,"G":100}
    return h,{pid:f"{1988+pid%10}-07-02" for pid in range(120)}

def test_rolling_training_ignores_future():
    h,b=history()
    a=train(h,b,"bat",2025)
    h[2026][0]["K"]=399
    assert a==train(h,b,"bat",2025)
    assert all(q["folds"]==[2023,2024,2025] for q in a.values())
    pools={k:pooled(h,"bat",k,2026,q["decay"]) for k,q in a.items()}
    row=make_line(h,"bat",0,2026,b[0],a,pools,{"x2b":.23,"x3b":.02})
    assert row["PA"]>0
    assert row["H"]==pytest.approx(sum(row[k] for k in ("1B","2B","3B","HR")),abs=3e-6)
    assert 0<=row["H"]<=row["AB"]
    assert age_in("2000-07-02",2026)==25

def test_availability_and_lineups_no_input_mutation():
    lg=synthetic_league(4,seed=7);t=next(iter(lg.teams.values()))
    state=TeamState();before=deepcopy(t.to_dict())
    for pid in t.roster:
        p=lg.players[pid]
        if not p.is_pitcher:p.proj["bat"]={"G":90,"PA":360}
    s=SimSettings(stochastic_availability=True,injury_daily_prob=1.,injury_mean_days=10.)
    temp=availability_team(t,lg,state,1,random.Random(3),s)
    assert state.injury_events>0
    assert t.to_dict()==before
    assert set(temp.roster)<=set(t.roster+t.reserves)
    injuries=state.injury_events
    availability_team(t,lg,state,1,random.Random(4),s)
    assert state.injury_events==injuries
    lu=allocate_lineup(t.lineup_R,t,lg,state,random.Random(3),"R")
    assert len(lu)==len({pid for pid,_ in lu})==9
    assert {pos for _,pos in lu}=={pos for _,pos in t.lineup_R}
    record_starts(state,lu)
    assert state.games==1 and sum(state.starts.values())==9

def test_forecast_season_deterministic_and_accounted():
    lg=synthetic_league(4,seed=8)
    for p in lg.players.values():
        if p.is_pitcher:p.proj["pit"]={"BF":300,"GS":10}
        else:p.proj["bat"]={"PA":400,"G":100}
    a,b=list(lg.teams)[:2]
    schedule=[{"date":f"2026-04-{i+1:02d}","away":a,"home":b,"park":lg.teams[b].venue_id}
              for i in range(8)]
    s=SimSettings(stochastic_availability=True,projected_playing_time=True,injury_daily_prob=.03)
    before=deepcopy(lg.to_dict())
    r=simulate_season(lg,s,seed=77,schedule=schedule)
    r2=simulate_season(lg,s,seed=77,schedule=schedule)
    assert r==r2 and lg.to_dict()==before
    assert len(r["games"])==8
    assert sum(c["PA"] for c in r["bat"].values())==sum(c["BF"] for c in r["pit"].values())

def test_archive_and_move_cutoff(tmp_path):
    lg=synthetic_league(4,seed=9)
    p=next(iter(lg.players.values()))
    path=tmp_path/"bat.csv"
    path.write_text(f"Name,MLBAMID,PA,AB,H,SO,BB,HR\nTest,{p.id},500,450,120,100,50,20\n")
    m={"target":2026,"files":[{"path":"bat.csv","kind":"bat","system":"steamer",
        "scope":"preseason","source":"fixture","published":"2025-12-01",
        "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}]}
    manifest=tmp_path/"manifest.json";manifest.write_text(json.dumps(m))
    # Synthetic league IDs can be negative; archive parser only requires IDs present.
    work,reports=apply_archive(lg,manifest,2026,"2025-12-31")
    assert work.players[p.id].proj["bat"]["PA"]==500
    assert reports[0]["matched"]==1 and not p.proj
    m["files"][0]["published"]="2026-05-01";manifest.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="preseason"):
        apply_archive(lg,manifest,2026,"2025-12-31")
    moves=tmp_path/"moves.csv"
    moves.write_text(f"date,mlbam,from_team,to_team,active\n2026-06-01,{p.id},{lg.team_of(p.id)},,false\n")
    with pytest.raises(ValueError,match="cutoff"):
        apply_known_moves(lg,moves,"2025-12-31")

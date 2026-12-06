"""2026 chronological-input holdout. No 2026 performance enters ratings.

The upgraded settings were selected using 2026 retrospective tests, so this is
a chronological data holdout, NOT a fully untouched model-selection test.
Freeze 2025-12-31 40-man rosters and 2023-25 data (weights 0.6,0.8,1).
Condition on realized regular-season schedule only; no boxscores/deployments.
Compare pre-upgrade-equivalent settings, revised settings, and naive benchmarks.
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bbsim import paths
from bbsim.data import sources
from bbsim.data.http import cached_json
from bbsim.data.build import build_league, build_schedule, _counts, BAT_MAP, PIT_MAP
from bbsim.engine.season import simulate_season, standings_from_games
from bbsim.engine.settings import SimSettings
from bbsim.model.depth import validate_team
from validate_2026 import total, metrics

CUTOFF="2025-12-31"
TRAIN=(2025,2024,2023)
WEIGHTS=(1.,.8,.6)
YEAR=2026
REPS=int(os.getenv("HOLDOUT_REPS","10"))
SEEDS=list(range(202600,202600+REPS))

def score(x,y,w=None):
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    e=y-x
    r=float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else None
    return {"MAE":float(np.average(abs(e),weights=w)),
            "RMSE":float(np.sqrt(np.average(e**2,weights=w))),
            "bias":float(np.average(e,weights=w)), "r":r}

def final_games(raw, idmap):
    out={}
    for g in raw:
        if g.get("gameType")!="R" or g.get("status",{}).get("abstractGameState")!="Final":
            continue
        a,h=g["teams"]["away"],g["teams"]["home"]
        if "score" not in a or "score" not in h or a["score"]==h["score"]:
            # An administratively final/cancelled/tied entry is not a completed
            # scored regular-season game. Exclude, never invent a score.
            continue
        away,home=idmap[a["team"]["id"]],idmap[h["team"]["id"]]
        out[g["gamePk"]]={"away":away,"home":home,"away_runs":a["score"],"home_runs":h["score"],
            "winner":home if h["score"]>a["score"] else away,"tie":False,"innings":9}
    return out

def frozen_league():
    teams=sources.teams(2025)
    assert len(teams)==30
    def one(t):
        d=cached_json(f"{sources.MLB}/teams/{t['id']}/roster",
            paths.raw_dir(2025)/"rosters"/f"{t['id']}_40Man_date_{CUTOFF}.json",
            {"rosterType":"40Man","date":CUTOFF})
        rows=d.get("roster",[])
        if not 20<=len(rows)<=55:
            raise RuntimeError(f"Invalid dated roster for {t['id']}: {len(rows)}")
        return t["id"],rows
    with ThreadPoolExecutor(max_workers=5) as ex:
        snapshot=dict(ex.map(one,teams))
    # De-duplicate repeated rows within each club. If the historical endpoint
    # lists one player for multiple teams, exclude that ambiguous assignment
    # rather than use current team or any 2026 data to resolve it.
    snapshot={tid:list({r["person"]["id"]:r for r in rows}.values()) for tid,rows in snapshot.items()}
    owner=Counter(r["person"]["id"] for rows in snapshot.values() for r in rows)
    ambiguous={pid for pid,n in owner.items() if n>1}
    if len(ambiguous)>0.05*len(owner):
        raise RuntimeError(f"Dated roster snapshot unreliable: {len(ambiguous)} ambiguous players")
    snapshot={tid:[r for r in rows if r["person"]["id"] not in ambiguous] for tid,rows in snapshot.items()}
    print(f"Dated roster ambiguity exclusions: {len(ambiguous)}",flush=True)
    # 40-man snapshot only, not modern active-roster endpoint; builder selects 26
    # on training data. All other sources receive historical season arguments.
    def roster(team_id,season,roster_type="40Man",current=True,*a,**kw):
        assert season==2025 and not current
        return snapshot[team_id] if roster_type=="40Man" else []
    with patch.object(sources,"roster",roster):
        lg=build_league(2025,list(TRAIN),list(WEIGHTS),current_rosters=False,minors=False)
    for t in lg.teams.values():
        problems=validate_team(t,lg)
        if problems: raise RuntimeError(f"{t.abbr}: {problems}")
        if not set(t.roster+t.reserves)<=set(r["person"]["id"] for r in snapshot[t.id]):
            raise RuntimeError("Roster provenance mismatch")
    assert lg.meta["stats_seasons"]==list(TRAIN)
    assert all(not p.proj and not p.fg_advanced and not p.mle_bat and not p.mle_pit for p in lg.players.values())
    lg.meta["ambiguous_roster_ids_excluded"]=sorted(ambiguous)
    lg.meta["roster_as_of"]=CUTOFF
    lg.meta["holdout_season"]=YEAR
    return lg,snapshot

def run(lg,s,label):
    all_metrics=[]; team_samples=defaultdict(list)
    availability=[]
    accum={k:defaultdict(lambda:defaultdict(float)) for k in ("bat","pit")}
    for i,seed in enumerate(SEEDS):
        r=simulate_season(lg,s,seed=seed,schedule=lg.schedule)
        b,p=total(r["bat"].values()),total(r["pit"].values())
        assert len(r["games"])==len(lg.schedule)
        assert b["PA"]==p["BF"] and b["R"]==p["R"]
        assert b["H"]==b["1B"]+b["2B"]+b["3B"]+b["HR"]==p["H"]
        for k in ("K","BB","HBP","HR"): assert b[k]==p[k]
        all_metrics.append(metrics(b,p,len(lg.schedule),r["games"]))
        availability.append(r.get("availability",{}))
        for team,v in r["standings"].items(): team_samples[team].append(v)
        for k in accum:
            for pid,c in r[k].items():
                for stat,v in c.items(): accum[k][pid][stat]+=v
        print(f"{label} {i+1}/{REPS}: {len(r['games'])} games; R/team-game={all_metrics[-1]['R/team-game']:.4f}",flush=True)
    return {"availability":availability,"league":{k:{"mean":float(np.mean([m[k] for m in all_metrics])),
                           "sd":float(np.std([m[k] for m in all_metrics],ddof=1))}
                       for k in all_metrics[0] if all(m[k] is not None for m in all_metrics)},
            "teams":{team:{k:float(np.mean([r[k] for r in rows])) for k in ("W","RS","RA")}
                     |{"win_sd":float(np.std([r["W"] for r in rows],ddof=1)),
                        "win_samples":[r["W"] for r in rows]} for team,rows in team_samples.items()},
            "players":{k:{pid:dict(c) for pid,c in v.items()} for k,v in accum.items()}}

def main():
    if REPS<2: raise ValueError("At least two replicates required")
    lg,snapshot=frozen_league()
    raw=sources.schedule(YEAR)
    idmap={t.id:t.abbr for t in lg.teams.values()}
    # Schedule only: discard outcomes and personnel before giving it to engine.
    # Score presence and non-tie are used only to identify completed fixtures,
    # as in the earlier retrospective test; the engine receives no scores.
    def completed(g):
        if g.get("gameType")!="R" or g.get("status",{}).get("abstractGameState")!="Final":
            return False
        a,h=g["teams"]["away"],g["teams"]["home"]
        return "score" in a and "score" in h and a["score"]!=h["score"]
    fixtures=[{k:g[k] for k in ("gameType","gamePk","officialDate","gameDate","venue","teams","status")
               if k in g} for g in raw if completed(g)]
    print(f"Completed scored fixture records: {len(fixtures)}",flush=True)
    for g in fixtures:
        g["teams"]={side:{"team":{"id":g["teams"][side]["team"]["id"]}} for side in ("away","home")}
        g["status"]={"detailedState":"Final"}
    lg.schedule=build_schedule(fixtures,idmap,lg)
    assert len(lg.schedule)==2429 and len({g["pk"] for g in lg.schedule})==len(lg.schedule)
    assert all(set(g)=={"date","away","home","park","pk"} for g in lg.schedule)
    lg.season=YEAR
    lg.name="2026 holdout from 2025-12-31 rosters and 2023–2025 stats"
    # Save and hash the exact input before running any forecast or scoring.
    lg.save("holdout_input_2026.json.gz")
    digest=hashlib.sha256(Path("holdout_input_2026.json.gz").read_bytes()).hexdigest()
    base=SimSettings(talent_source="stats",use_minors=False,historical_deployment=False,
        historical_exposure_calibration=False,pitcher_k_regression_scale=1.,
        pitcher_hrfb_weight=0.,steal_mult=1.,steal_success_logit=0.,advance_aggression=1.)
    new=SimSettings(talent_source="stats",use_minors=False,historical_deployment=False)
    forecast_mode=os.getenv("HOLDOUT_FORECAST","0")=="1"
    forecast_report=None
    projected_lg=lg
    if forecast_mode:
        from copy import deepcopy
        from bbsim.data.forecast import attach_forecasts
        projected_lg=deepcopy(lg)
        forecast_report=attach_forecasts(projected_lg,YEAR)
        projected_lg.save("holdout_forecast_input_2026.json.gz")
        base=new
        new=new.copy(talent_source="projections",projected_playing_time=True,
                     stochastic_availability=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as ex:
        jobs={"baseline":ex.submit(run,lg,base,"baseline"),"upgraded":ex.submit(run,projected_lg,new,"upgraded")}
        results={k:f.result() for k,f in jobs.items()}
    Path("holdout_predictions_2026.json").write_text(json.dumps(results,allow_nan=False))
    # Outcomes only enter the scoring stage, after both forecasts are complete.
    actual=final_games(raw,idmap)
    assert set(actual)=={g["pk"] for g in lg.schedule}
    act=list(actual.values())
    actual_st=standings_from_games(act,lg)
    prior_st=standings_from_games(list(final_games(sources.schedule(2025),idmap).values()),lg)
    actual_player={}
    for label,group,mapping in (("bat","hitting",BAT_MAP),("pit","pitching",PIT_MAP)):
        acc=defaultdict(lambda:defaultdict(float))
        for row in sources.season_stats(group,YEAR):
            for k,v in _counts(row["stat"],mapping,1).items(): acc[row["player"]["id"]][k]+=v
        actual_player[label]=acc
    actual_b=total(actual_player["bat"].values())
    actual_p=total(actual_player["pit"].values())
    assert actual_b["R"]==sum(g["away_runs"]+g["home_runs"] for g in act)
    obs=metrics(actual_b,actual_p,len(act),act)
    obs.pop("extra-inning game %",None)
    team_rows=[]
    for team,st in sorted(actual_st.items()):
        n=st["W"]+st["L"]
        prior=prior_st[team]
        row={"team":team,"observed":{k:st[k] for k in ("W","RS","RA")},
             "prior_winpct":n*prior["W"]/max(1,prior["W"]+prior["L"]),
             "even":n/2}
        for label,r in results.items():
            row[label]=r["teams"][team]
        team_rows.append(row)
    team_scores={}
    for label in results:
        team_scores[label]={k:score([r["observed"][k] for r in team_rows],
                                     [r[label][k] for r in team_rows]) for k in ("W","RS","RA")}
    for label in ("prior_winpct","even"):
        team_scores[label]={"W":score([r["observed"]["W"] for r in team_rows],[r[label] for r in team_rows])}
    player_scores={}
    for label,nkey,min_actual in (("bat","PA",300),("pit","BF",200)):
        observed=actual_player[label]
        eligible={pid:c for pid,c in observed.items() if c[nkey]>=min_actual}
        models=[r["players"][label] for r in results.values()]
        ids=[pid for pid in eligible if all(pid in a and a[pid][nkey]/REPS>=100 for a in models)]
        # Identical matched player set for both models and historical raw-rate benchmark.
        ids=[pid for pid in ids if pid in lg.players and
            (lg.players[pid].batting if label=="bat" else lg.players[pid].pitching).get("all",{}).get(nkey,0)>0]
        if not ids: raise RuntimeError("No common player cohort")
        w=[eligible[pid][nkey] for pid in ids]
        data={"eligible":len(eligible),"common":len(ids),"coverage":len(ids)/len(eligible),
              "observed_exposure_coverage":sum(w)/sum(c[nkey] for c in eligible.values()),"rates":{}}
        for k in ("K","BB","HR"):
            x=[eligible[pid][k]/eligible[pid][nkey] for pid in ids]
            d={m:score(x,[a["players"][label][pid][k]/a["players"][label][pid][nkey] for pid in ids],w)
               for m,a in results.items()}
            history=[(lg.players[pid].batting if label=="bat" else lg.players[pid].pitching)["all"] for pid in ids]
            d["raw_history"]=score(x,[c[k]/c[nkey] for c in history],w)
            d["league_mean"]=score(x,[lg.lg["pa"][k]]*len(ids),w)
            data["rates"][k+"%"]=d
        # Playing-time forecasts are evaluated even when a rostered player
        # receives zero simulated or actual exposure; avoid survivorship filtering.
        rostered=sorted(lg.roster_map())
        if label=="bat":
            rostered=[pid for pid in rostered if lg.players[pid].pos!="P" or lg.players[pid].pa>0]
        else:
            rostered=[pid for pid in rostered if lg.players[pid].is_pitcher or lg.players[pid].bf>0]
        actual_time=[observed.get(pid,{}).get(nkey,0) for pid in rostered]
        data["playing_time"]={"rostered":len(rostered),"observed_total":sum(actual_time),
            "observed_league_fraction":sum(actual_time)/sum(c[nkey] for c in observed.values())}
        for mode,r in results.items():
            forecast_time=[r["players"][label].get(pid,{}).get(nkey,0)/REPS for pid in rostered]
            data["playing_time"][mode]=score(actual_time,forecast_time)
        player_scores[label]=data
    league={k:{"observed":v,**{label:r["league"][k] for label,r in results.items()}}
            for k,v in obs.items() if v is not None and all(k in r["league"] for r in results.values())}
    report={"year":YEAR,"cutoff":CUTOFF,"training":list(TRAIN),"weights":list(WEIGHTS),
        "forecast_mode":forecast_mode,"forecast_calibration":forecast_report,
        "method":"chronological-input holdout; 2026-tuned model settings; realized schedule; frozen 40-man snapshot",
        "input_sha256":digest,"reps_per_model":REPS,"seeds":SEEDS,"games_per_rep":len(act),
        "roster_coverage":{"ambiguous_excluded":len(lg.meta["ambiguous_roster_ids_excluded"]),"teams":len(snapshot),"40man_players":sum(len(v) for v in snapshot.values()),
                           "active_players":sum(len(t.roster) for t in lg.teams.values()),
                           "ratings_players":len(lg.players),"bat_profiles":sum(bool(p.bb_bat) for p in lg.players.values()),
                           "pit_profiles":sum(bool(p.bb_pit) for p in lg.players.values())},
        "settings":{"baseline":base.to_dict(),"upgraded":new.to_dict()},
        "availability":{k:v["availability"] for k,v in results.items()},
        "league":league,"team_scores":team_scores,"teams":team_rows,"player_scores":player_scores}
    report["method"] += "; rolling forecast calibration through 2025 and simulated availability" if forecast_mode else ""
    Path("holdout_2026.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("HOLDOUT_RESULT="+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__": main()

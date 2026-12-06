"""Retrospective MLB 2026 season replay, fixed rosters, actual regular-season schedule.

All observations are fetched from MLB Stats API. No simulated or assumed observations.
The 2026 player statistics also inform the ratings: this is in-sample calibration,
not an ex-ante forecast. No observed game scores enter the simulation.
"""
import json
import os
import sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bbsim.data import sources
from bbsim.data.build import build_league, _counts, BAT_MAP, PIT_MAP
from bbsim.engine.season import simulate_season, standings_from_games
from bbsim.engine.settings import SimSettings
from bbsim.model.depth import validate_team


def total(lines):
    result = defaultdict(float)
    for row in lines:
        for k, v in row.items():
            result[k] += v
    return result


def metrics(b, p, games, game_rows):
    div = lambda a, d: a / d if d else None
    bip = b["AB"] - b["K"] - b["HR"] + b["SF"]
    return {
        "R/team-game": div(sum(g["home_runs"] + g["away_runs"] for g in game_rows), 2*games),
        "K%": div(b["K"], b["PA"]), "BB%": div(b["BB"], b["PA"]),
        "HBP%": div(b["HBP"], b["PA"]), "HR%": div(b["HR"], b["PA"]),
        "BABIP": div(b["H"] - b["HR"], bip),
        "AVG": div(b["H"], b["AB"]),
        "OBP": div(b["H"]+b["BB"]+b["HBP"], b["AB"]+b["BB"]+b["HBP"]+b["SF"]),
        "SLG": div(b["H"]+b["2B"]+2*b["3B"]+3*b["HR"], b["AB"]),
        "2B/team-game": div(b["2B"], 2*games), "3B/team-game": div(b["3B"], 2*games),
        "SB/team-game": div(b["SB"], 2*games), "CS/team-game": div(b["CS"], 2*games),
        "GIDP/team-game": div(b["GIDP"], 2*games), "NP/PA": div(p["NP"], p["BF"]),
        "ER/R": div(p["ER"], p["R"]),
        "home win %": div(sum(g["home_runs"]>g["away_runs"] for g in game_rows), games),
        "one-run game %": div(sum(abs(g["home_runs"]-g["away_runs"])==1 for g in game_rows), games),
        "extra-inning game %": div(sum(g.get("innings",9)>9 for g in game_rows), games),
        "runs SD": float(np.std([g[k] for g in game_rows for k in ("away_runs","home_runs")])),
    }


def main():
    year=2026
    reps=int(os.getenv("VALIDATION_REPS","10"))
    use_deployment=os.getenv("VALIDATION_DEPLOYMENT","0")=="1"
    # Prefetch independent historical rosters with bounded concurrency; the
    # ordinary builder reads the same cache. No retries beyond existing client.
    teams=sources.teams(year)
    if len(teams)!=30: raise RuntimeError(f"Expected 30 MLB teams, got {len(teams)}")
    def roster_task(item):
        t, kind=item
        return sources.roster(t["id"],year,kind,False)
    with ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(roster_task, [(t,k) for t in teams for k in ("40Man","active")]))
    lg=build_league(year,[year],schedule_season=year,current_rosters=False,minors=False)
    assert len(lg.teams)==30
    for t in lg.teams.values():
        errs=validate_team(t,lg)
        if errs: raise RuntimeError(f"Invalid roster {t.abbr}: {errs}")
    raw=sources.schedule(year)
    idmap={t.id:t.abbr for t in lg.teams.values()}
    observed={}
    for g in raw:
        if g.get("gameType")!="R" or g.get("status",{}).get("abstractGameState")!="Final":
            continue
        a,h=g["teams"]["away"],g["teams"]["home"]
        if "score" not in a or "score" not in h or a["score"]==h["score"]: continue
        observed[g["gamePk"]]={"away":idmap[a["team"]["id"]],"home":idmap[h["team"]["id"]],
            "away_runs":a["score"],"home_runs":h["score"],
            "winner":idmap[h["team"]["id"]] if h["score"]>a["score"] else idmap[a["team"]["id"]],
            "tie":False,"innings":g.get("linescore",{}).get("currentInning")}
    schedule=[g for g in lg.schedule if g["pk"] in observed]
    if len(schedule)!=len(observed) or not 2400<=len(schedule)<=2435:
        raise RuntimeError(f"Incomplete final schedule {len(schedule)}/{len(observed)}")
    if len({g["pk"] for g in schedule})!=len(schedule): raise RuntimeError("Duplicate games")
    deployment_report=None
    if use_deployment:
        from bbsim.data.deployment import attach_deployments
        deployment_report=attach_deployments(lg,schedule,year,workers=12)
        if deployment_report["matched"]/len(schedule)<.95:
            raise RuntimeError(f"Incomplete historical deployment: {deployment_report}")
    # Standard schedule payload may not include innings. Don't impute observed value.
    obs_games=list(observed.values())
    have_innings=all(g["innings"] is not None for g in obs_games)
    if not have_innings:
        for g in obs_games: g["innings"]=9
    actual_b=total(_counts(r["stat"],BAT_MAP,1) for r in sources.season_stats("hitting",year))
    actual_p=total(_counts(r["stat"],PIT_MAP,1) for r in sources.season_stats("pitching",year))
    observed_runs=sum(g["away_runs"]+g["home_runs"] for g in obs_games)
    if abs(actual_b["R"]-observed_runs)>0:
        raise RuntimeError(f"Player/schedule run reconciliation failed {actual_b['R']} vs {observed_runs}")
    obs=metrics(actual_b,actual_p,len(schedule),obs_games)
    if not have_innings: obs["extra-inning game %"]=None
    actual_st=standings_from_games(obs_games,lg)
    s=SimSettings(talent_source="stats", historical_deployment=use_deployment)
    all_metrics=[]; team_samples=defaultdict(list); bat_samples=defaultdict(lambda:defaultdict(float)); pit_samples=defaultdict(lambda:defaultdict(float))
    for i in range(reps):
        r=simulate_season(lg,s,seed=202600+i,schedule=schedule)
        b,p=total(r["bat"].values()),total(r["pit"].values())
        assert len(r["games"])==len(schedule)
        assert b["PA"]==p["BF"] and b["R"]==p["R"]
        assert b["H"]==b["1B"]+b["2B"]+b["3B"]+b["HR"]==p["H"]
        for k in ("K","BB","HBP","HR"): assert b[k]==p[k]
        all_metrics.append(metrics(b,p,len(schedule),r["games"]))
        for team,v in r["standings"].items(): team_samples[team].append(v)
        for label,acc in (("bat",bat_samples),("pit",pit_samples)):
            for pid,line in r[label].items():
                for k,v in line.items(): acc[pid][k]+=v
        print(f"rep {i+1}/{reps}: {len(r['games'])} games; R/team-game={all_metrics[-1]['R/team-game']:.4f}",flush=True)
    league={}
    for k,v in obs.items():
        values=[m[k] for m in all_metrics]
        if v is None or any(x is None for x in values): continue
        league[k]={"observed":v,"sim_mean":float(np.mean(values)),"sim_sd":float(np.std(values,ddof=1)) if reps>1 else None}
    team_rows=[]
    for team,v in sorted(actual_st.items()):
        a=team_samples[team]; wins=[x["W"] for x in a]
        team_rows.append({"team":team,"obs_w":v["W"],"sim_w":float(np.mean(wins)),
            "sim_w_sd":float(np.std(wins,ddof=1)) if reps>1 else None,
            "sim_w_min":min(wins),"sim_w_max":max(wins),
            "obs_rs":v["RS"],"sim_rs":float(np.mean([x["RS"] for x in a])),
            "obs_ra":v["RA"],"sim_ra":float(np.mean([x["RA"] for x in a]))})
    scores={}
    for key,ob,si in (("wins","obs_w","sim_w"),("runs_scored","obs_rs","sim_rs"),("runs_allowed","obs_ra","sim_ra")):
        x=np.array([r[ob] for r in team_rows]);y=np.array([r[si] for r in team_rows])
        scores[key]={"MAE":float(np.mean(abs(y-x))),"RMSE":float(np.sqrt(np.mean((y-x)**2))),"r":float(np.corrcoef(x,y)[0,1])}
    players={}
    for label,group,fields,nkey,minimum,acc in (("bat","hitting",BAT_MAP,"PA",300,bat_samples),("pit","pitching",PIT_MAP,"BF",200,pit_samples)):
        raw_player=defaultdict(lambda:defaultdict(float))
        for row in sources.season_stats(group,year):
            for k,v in _counts(row["stat"],fields,1).items(): raw_player[row["player"]["id"]][k]+=v
        eligible={pid:c for pid,c in raw_player.items() if c[nkey]>=minimum}
        pairs=[(c,acc[pid]) for pid,c in eligible.items() if pid in acc and acc[pid][nkey]/reps>=100]
        results={}
        for key in ("K","BB","HR"):
            if not pairs: continue
            x=np.array([a[key]/a[nkey] for a,b in pairs]); y=np.array([b[key]/b[nkey] for a,b in pairs]); w=np.array([a[nkey] for a,b in pairs])
            results[key+"%"]={"RMSE":float(np.sqrt(np.average((y-x)**2,weights=w))),"bias":float(np.average(y-x,weights=w)),"r":float(np.corrcoef(x,y)[0,1])}
        players[label]={"eligible":len(eligible),"matched":len(pairs),"rates":results}
    report={"year":year,"method":"in-sample retrospective; "+("game-specific starting lineups/staff" if use_deployment else "fixed historical rosters")+"; no projections/MLEs or FanGraphs advanced CSV",
        "deployment":deployment_report, "settings":s.to_dict(),
        "games_per_rep":len(schedule),"reps":reps,"seeds":[202600,202600+reps-1],
        "source":"MLB Stats API final regular-season scores and player totals; Baseball Savant profiles when available",
        "coverage":{"players":len(lg.players),"bat_profiles":sum(bool(p.bb_bat) for p in lg.players.values()),"pit_profiles":sum(bool(p.bb_pit) for p in lg.players.values())},
        "league":league,"teams":team_rows,"team_scores":scores,"player_rate_scores":players}
    out=Path("validation_2026.json")
    out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print("VALIDATION_RESULT="+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__": main()

"""Reproducible multi-season action calibration experiment; no target-year inputs in ratings."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bbsim import paths
from bbsim.data import sources
from bbsim.data.http import cached_json
from bbsim.data.build import build_league,build_schedule,_counts,BAT_MAP
from bbsim.data.forecast import attach_forecasts
from bbsim.model.depth import validate_team
from bbsim.engine import score_calibration as cal
from bbsim.engine.settings import gui_defaults
from bbsim.engine.season import simulate_season

TRAIN=(2023,2024)
VALID=2025
TEST=2026
N=16
REPS=3
FINAL_REPS=20
SEED=57

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))
def read(path):return json.loads(Path(path).read_text())
def prepare(year,root):
    prev=year-1;cutoff=f"{prev}-12-31";training=[prev,prev-1,prev-2]
    teams=sources.teams(prev)
    if len(teams)!=30:raise ValueError("Expected 30 MLB clubs")
    def one(t):
        raw=cached_json(f"{sources.MLB}/teams/{t['id']}/roster",
            paths.raw_dir(prev)/"rosters"/f"{t['id']}_40Man_date_{cutoff}.json",
            {"rosterType":"40Man","date":cutoff})
        rows=raw.get("roster",[])
        if not 20<=len(rows)<=55:raise ValueError(f"Invalid roster {t['id']}: {len(rows)}")
        return t["id"],list({r["person"]["id"]:r for r in rows}.values())
    with ThreadPoolExecutor(max_workers=5) as ex:snapshot=dict(ex.map(one,teams))
    counts=Counter(r["person"]["id"] for rows in snapshot.values() for r in rows)
    ambiguous={pid for pid,n in counts.items() if n>1}
    if len(ambiguous)>.05*len(counts):raise ValueError("Unreliable historical roster snapshot")
    snapshot={tid:[r for r in rows if r["person"]["id"] not in ambiguous] for tid,rows in snapshot.items()}
    def roster(team_id,season,roster_type="40Man",current=True,*a,**kw):
        assert season==prev and not current
        return snapshot[team_id] if roster_type=="40Man" else []
    with patch.object(sources,"roster",roster):
        lg=build_league(prev,training,[1.,.8,.6],current_rosters=False,minors=False)
    for t in lg.teams.values():
        problems=validate_team(t,lg)
        if problems:raise ValueError(f"{t.abbr}: {problems}")
        if not set(t.roster+t.reserves)<=set(r["person"]["id"] for r in snapshot[t.id]):
            raise ValueError("Roster provenance mismatch")
    assert lg.meta["stats_seasons"]==training
    assert all(not p.proj and not p.fg_advanced and not p.mle_bat and not p.mle_pit and not p.synthetic for p in lg.players.values())
    lg.meta["roster_as_of"]=cutoff
    lg.meta["ambiguous_roster_ids_excluded"]=sorted(ambiguous)
    # Only earlier-year statistics in the forecast, including age estimation.
    attach_forecasts(lg,year,first=2016 if year==2023 else 2017)
    raw=sources.schedule(year);idmap={t.id:t.abbr for t in lg.teams.values()}
    fixtures=[];observations={}
    for g in raw:
        if g.get("gameType")!="R" or g.get("status",{}).get("abstractGameState")!="Final":continue
        a,h=g["teams"]["away"],g["teams"]["home"]
        if "score" not in a or "score" not in h or a["score"]==h["score"]:continue
        pk=g["gamePk"]
        observed=(idmap[a["team"]["id"]],idmap[h["team"]["id"]],a["score"],h["score"])
        if pk in observations:
            if observations[pk]!=observed:raise ValueError("Conflicting duplicate scored game")
            continue  # duplicate API entry, not another game
        observations[pk]=observed
        fixtures.append({**{k:g[k] for k in ("gamePk","officialDate","gameDate","venue","gameType") if k in g},
                         "teams":{s:{"team":{"id":g["teams"][s]["team"]["id"]}} for s in ("away","home")},
                         "status":{"detailedState":"Final"}})
    lg.schedule=build_schedule(fixtures,idmap,lg);lg.season=year;lg.name=f"{year} frozen forecasting sample"
    assert len(lg.schedule)==len(observations) and 2400<=len(lg.schedule)<=2435
    assert all(set(g)=={"date","away","home","park","pk"} for g in lg.schedule)
    settings,desc=gui_defaults(lg)
    if settings.talent_source!="projections":raise ValueError(f"Forecast coverage insufficient: {desc}")
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    leaguefile=f"league_{year}.json.gz";scorefile=f"scores_{year}.csv"
    lg.save(root/leaguefile)
    with (root/scorefile).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["pk","away","home","away_runs","home_runs"])
        for g in lg.schedule:w.writerow([g["pk"],*observations[g["pk"]]])
    c={}
    for row in sources.season_stats("hitting",year):
        for k,v in _counts(row["stat"],BAT_MAP,1.).items():c[k]=c.get(k,0)+v
    assert c["R"]==sum(r[2]+r[3] for r in observations.values())
    obs={k:c[k]/c["PA"] for k in ("K","BB","HR")}
    obs["BABIP"]=(c["H"]-c["HR"])/(c["AB"]-c["K"]-c["HR"]+c["SF"])
    obs.update({k:c[k]/(2*len(observations)) for k in ("2B","3B","SB","CS","GIDP")})
    item={"year":year,"league":leaguefile,"scores":scorefile,"cutoff":cutoff,
          "preseason_inputs_attested":True,"actions":obs}
    sample=cal.load_sample(item,root)
    write(root/f"sample_{year}.json",item)
    audit={"year":year,"games":len(sample.schedule),"players":len(lg.players),"ambiguous_excluded":len(ambiguous),
           "inputs_sha256":hashlib.sha256((root/leaguefile).read_bytes()).hexdigest(),
           "training_stats":training,"forecast_through":prev,"base_settings":settings.to_dict(),"actions":obs}
    write(root/f"audit_{year}.json",audit);print("SAMPLE_AUDIT="+json.dumps(audit),flush=True)

def samples(root,years):
    root=Path(root)
    return [cal.load_sample(read(root/f"sample_{y}.json"),root) for y in years]

def point(i,prior=None):
    rng=np.random.default_rng(SEED)
    if i==0:return cal.CENTER.copy()
    initial=[rng.uniform(cal.LOW,cal.HIGH) for _ in range(7)]
    if i<8:return initial[i-1]
    rows=[read(Path(prior)/f"candidate_{j}.json") for j in range(8)]
    points=[np.array(row["x"]) for row in rows]
    losses=[row["result"]["mean"]["loss"] for row in rows]
    # Batch surrogate proposals using distinct deterministic candidate pools.
    return cal.surrogate_candidate(points,losses,np.random.default_rng(SEED+100+i))

def candidate(i,root,out,prior):
    train=samples(root,TRAIN);x=point(i,prior)
    res=cal.evaluate(train,x,REPS)
    value=res["mean"]["loss"]+.025*float(np.sum(((x-cal.CENTER)/(cal.HIGH-cal.LOW))**2))
    row={"index":i,"x":x.tolist(),"regularized_loss":value,"result":res}
    write(Path(out)/f"candidate_{i}.json",row);print("CANDIDATE="+json.dumps(row),flush=True)

def select(root,out):
    rows=[read(Path(root)/f"candidate_{i}.json") for i in range(N)]
    best=min(rows,key=lambda r:r["regularized_loss"])
    row={"best":best,"baseline":rows[0],"candidates":rows,"train_years":list(TRAIN),
         "seed":SEED,"training_reps":REPS,"evaluation_reps":FINAL_REPS}
    write(Path(out)/"selection.json",row)
    print("LOCKED_SELECTION="+json.dumps({"best":best,"baseline":rows[0]}),flush=True)

def dist_metrics(x,y):
    # Reuse marginal CRPS implementation for sum and signed home-away margin.
    out=cal.score_draws(x,y)
    for label,fun in (("total",lambda a:a.sum(axis=-1)),("margin",lambda a:a[...,1]-a[...,0])):
        z=cal.score_draws(fun(x)[...,None],fun(y)[...,None])
        out.update({f"{label}_{k}":v for k,v in z.items()})
    p=np.mean((x[:,:,1]>x[:,:,0])+.5*(x[:,:,1]==x[:,:,0]),axis=0)
    win=(y[:,1]>y[:,0]).astype(float)
    out["brier"]=float(np.mean((p-win)**2))
    clipped=np.clip(p,.025,.975)
    out["win_logloss"]=float(-np.mean(win*np.log(clipped)+(1-win)*np.log(1-clipped)))
    out["win_calibration"]=[]
    for lo,hi in zip(np.linspace(0,1,6)[:-1],np.linspace(0,1,6)[1:]):
        mask=(p>=lo)&((p<hi) if hi<1 else (p<=hi))
        if mask.any():out["win_calibration"].append({"lo":float(lo),"hi":float(hi),"n":int(mask.sum()),
             "predicted":float(p[mask].mean()),"observed":float(win[mask].mean())})
    out["observed_mean"]=float(y.mean());out["predicted_mean"]=float(x.mean())
    out["observed_total_sd"]=float(y.sum(axis=-1).std());out["predicted_total_sd"]=float(x.sum(axis=-1).std())
    return out

def evaluate_locked(year,root,selection,out):
    sample=samples(root,[year])[0];base,_=gui_defaults(sample.league)
    locked=read(selection);x=np.array(locked["best"]["x"])
    results={};drawsets={}
    for label,w in (("baseline",cal.CENTER),("candidate",x)):
        s=base if np.array_equal(w,cal.CENTER) else cal.settings_for(base,w)
        draws=[];actions=[]
        for rep in range(FINAL_REPS):
            r=simulate_season(sample.league,s,seed=year*1000+100+rep,schedule=sample.schedule)
            if len(r["games"])!=len(sample.schedule):raise ValueError("Incomplete simulation")
            draws.append([[g["away_runs"],g["home_runs"]] for g in r["games"]])
            actions.append(cal.action_rates(r,len(sample.schedule)))
            b=sum(c["R"] for c in r["bat"].values());p=sum(c["R"] for c in r["pit"].values())
            assert b==p==sum(g["away_runs"]+g["home_runs"] for g in r["games"])
            assert sum(c["PA"] for c in r["bat"].values())==sum(c["BF"] for c in r["pit"].values())
            print(f"{year} {label} replicate {rep+1}/{FINAL_REPS}",flush=True)
        d=np.asarray(draws,float);drawsets[label]=d
        q=dist_metrics(d,sample.scores)
        q["rates"]={k:float(np.mean([a[k] for a in actions])) for k in cal.ACTION_KEYS}
        q["action_error"]=float(np.mean([((q["rates"][k]-sample.actions[k])/sample.actions[k])**2 for k in cal.ACTION_KEYS]))
        results[label]=q
    a,b=results["baseline"],results["candidate"]
    passed=bool(locked["best"]["index"]!=0 and b["crps"]<a["crps"] and b["rmse"]<a["rmse"] and b["action_error"]<=a["action_error"]*1.10+1e-6)
    row={"year":year,"games":len(sample.schedule),"reps":FINAL_REPS,"gate_passed":passed,
         "observed_actions":sample.actions,"results":results,"base_settings":base.to_dict()}
    write(Path(out)/f"evaluation_{year}.json",row)
    np.savez_compressed(Path(out)/f"draws_{year}.npz",observed=sample.scores,**drawsets)
    print("EVALUATION="+json.dumps(row),flush=True)

def report(selection,evaldir,out):
    locked=read(selection);v=read(Path(evaldir)/"evaluation_2025.json");t=read(Path(evaldir)/"evaluation_2026.json")
    if v["base_settings"]!=t["base_settings"]:raise ValueError("Base settings differ")
    result={"format":"bbsim-score-calibration-1","accepted":v["gate_passed"] and t["gate_passed"],
            "weights":dict(zip(cal.NAMES,locked["best"]["x"])),
            "base_settings":v["base_settings"],"train_years":list(TRAIN),"validation_years":[VALID],
            "additional_evaluation_years":[TEST],"candidates":N,"replicates":REPS,"evaluation_replicates":FINAL_REPS,"seed":SEED,
            "train_baseline":locked["baseline"]["result"],"train_candidate":locked["best"]["result"],
            "validation_baseline":{"mean":v["results"]["baseline"],"seasons":[v["results"]["baseline"]]},
            "validation_candidate":{"mean":v["results"]["candidate"],"seasons":[v["results"]["candidate"]]},
            "evaluation_2025":v,"evaluation_2026":t,"candidate_trace":locked["candidates"],
            "limitations":"Historical reconstruction; 2026 informed earlier model development. Surrogate proposals generated in a batch; no external preseason projections. Fixed December rosters and simulated availability."}
    write(Path(out)/"calibration_report.json",result);print("CALIBRATION_REPORT="+json.dumps(result),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","candidate","select","evaluate","report"])
    p.add_argument("--year",type=int);p.add_argument("--index",type=int);p.add_argument("--root",default="calibration_data")
    p.add_argument("--out",default="calibration_results");p.add_argument("--prior");p.add_argument("--selection")
    a=p.parse_args()
    if a.stage=="prepare":prepare(a.year,a.out)
    elif a.stage=="candidate":candidate(a.index,a.root,a.out,a.prior)
    elif a.stage=="select":select(a.root,a.out)
    elif a.stage=="evaluate":evaluate_locked(a.year,a.root,a.selection,a.out)
    else:report(a.selection,a.root,a.out)

"""Paired rolling-origin comparison on frozen preseason samples.

Every candidate is locked before scoring. Bootstrap paired weekly blocks
within each season to quantify score-difference uncertainty; also report
replicate variation and club-level run/win metrics.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .score_calibration import load_manifest,score_draws,action_rates,ACTION_KEYS
from .settings import gui_defaults
from .season import simulate_season

def block_interval(delta,dates,seed=7,nboot=1000):
    from datetime import date
    blocks={}
    for i,d in enumerate(dates):
        day=date.fromisoformat(d[:10]).toordinal()//7
        blocks.setdefault(day,[]).append(i)
    groups=list(blocks.values())
    sums=np.array([np.sum(delta[g]) for g in groups]);sizes=np.array([len(g) for g in groups])
    rng=np.random.default_rng(seed);ix=rng.integers(0,len(groups),(nboot,len(groups)))
    draws=sums[ix].sum(axis=1)/sizes[ix].sum(axis=1)
    return [float(x) for x in np.quantile(draws,[.025,.975])]

def club_errors(games,draws,obs):
    teams=sorted({g[k] for g in games for k in ("away","home")})
    def tally(arr):
        out={t:np.zeros(3) for t in teams}
        for g,(a,h) in zip(games,arr):
            out[g["away"]]+=(a,h,float(a>h)+.5*float(a==h))
            out[g["home"]]+=(h,a,float(h>a)+.5*float(a==h))
        return np.array([out[t] for t in teams])
    actual=tally(obs);pred=np.mean([tally(r) for r in draws],axis=0)
    metrics={}
    for j,k in enumerate(("RS","RA","W")):
        x,y=actual[:,j],pred[:,j];e=y-x
        metrics[k]={"MAE":float(np.mean(abs(e))),"RMSE":float(np.sqrt(np.mean(e**2))),
                    "r":float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None}
    return metrics

def benchmark(sample,reps=10,seed=710):
    if reps<2:raise ValueError("At least two replicates")
    base,_=gui_defaults(sample.league)
    candidate=base.copy(projected_playing_time=True,quota_playing_time=True)
    result={};draws={}
    for mode,s in (("baseline",base),("candidate",candidate)):
        x=[];actions=[]
        for rep in range(reps):
            r=simulate_season(sample.league,s,seed=seed+sample.year*1000+rep,schedule=sample.schedule)
            if len(r["games"])!=len(sample.schedule):raise ValueError("Incomplete simulation")
            x.append([[g["away_runs"],g["home_runs"]] for g in r["games"]])
            actions.append(action_rates(r,len(sample.schedule)))
        a=np.asarray(x,float);draws[mode]=a
        q=score_draws(a,sample.scores)
        q["clubs"]=club_errors(sample.schedule,a,sample.scores)
        q["run_mean_sd"]=float(np.std(a.mean(axis=(1,2)),ddof=1))
        q["rates"]={k:float(np.mean([r[k] for r in actions])) for k in ACTION_KEYS}
        q["action_error"]=float(np.mean([((q["rates"][k]-sample.actions[k])/sample.actions[k])**2 for k in ACTION_KEYS]))
        result[mode]=q
    obs=sample.scores
    old,new=draws["baseline"].mean(axis=0),draws["candidate"].mean(axis=0)
    diff=np.mean((new-obs)**2-(old-obs)**2,axis=1)
    interval=block_interval(diff,[g["date"] for g in sample.schedule])
    return {"year":sample.year,"games":len(sample.schedule),"reps":reps,"results":result,
            "paired_score_mse_delta":float(diff.mean()),"paired_week_block_95_interval":interval,
            "candidate_improvement_supported":interval[1]<0 and result["candidate"]["action_error"]<=1.1*result["baseline"]["action_error"]+1e-6}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",required=True);p.add_argument("--output",required=True)
    p.add_argument("--reps",type=int,default=10);a=p.parse_args()
    train,valid=load_manifest(a.manifest)
    # Report earlier folds separately; only later samples count toward acceptance.
    report={"training_diagnostics":[benchmark(s,a.reps) for s in train],"validation":[benchmark(s,a.reps) for s in valid]}
    report["accepted"]=all(s["candidate_improvement_supported"] for s in report["validation"])
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("ROLLING_BENCHMARK="+json.dumps(report),flush=True)
if __name__=="__main__":main()

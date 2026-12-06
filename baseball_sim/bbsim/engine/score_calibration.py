"""Optional supervised simulation-based score calibration.

Fit bounded event weights using only earlier seasons. A ridge-regression
surrogate proposes candidates, which must be evaluated by the real simulator.
Later-season validation is used once, to report whether the candidate passes
the predeclared score and action-fidelity gates. No scores are changed after play.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import numpy as np
from .settings import SimSettings, gui_defaults
from .season import simulate_season
from ..model.league import League

NAMES=("action_k","action_bb","action_hr","action_babip","action_x2","action_x3","action_dp",
       "steal_mult","steal_success_logit","advance_aggression")
# Last three are multipliers/additive shift around current preset; all other
# values are absolute odds/probability multipliers around one.
LOW=np.array([.7]*7+[.7,-.25,.7])
HIGH=np.array([1.3]*7+[1.3,.25,1.3])
CENTER=np.array([1.]*8+[0.,1.])
ACTION_KEYS=("K","BB","HR","BABIP","2B","3B","SB","CS","GIDP")

@dataclass
class Sample:
    league: League
    year: int
    schedule: list
    scores: np.ndarray
    actions: dict

def load_sample(item,root):
    lg=League.load(root/item["league"])
    year=int(item["year"])
    seasons=lg.meta.get("stats_seasons",[])
    if not seasons or max(map(int,seasons))>=year or lg.season!=year:
        raise ValueError("Use a frozen target-year league built exclusively from earlier stats")
    # The manifest attests roster/other inputs were available before target.
    from datetime import date
    cutoff=date.fromisoformat(item["cutoff"])
    if cutoff>=date(year,3,1) or not item.get("preseason_inputs_attested"):
        raise ValueError("A pre-March target-year cutoff and preseason input attestation are required")
    if any(p.synthetic for p in lg.players.values()):
        raise ValueError("Historical calibration requires real player records")
    for p in lg.players.values():
        for kind in ("bat","pit"):
            if not p.proj.get(kind):continue
            prov=p.proj.get("provenance",{}).get(kind,{})
            if prov.get("target")!=year:
                raise ValueError("Projection target/provenance missing or incorrect")
            if "through" in prov and int(prov["through"])>=year:
                raise ValueError("Forecast uses future data")
            if "cutoff" in prov and date.fromisoformat(prov["cutoff"])>cutoff:
                raise ValueError("Projection cutoff is later than sample cutoff")
            if "through" not in prov and "cutoff" not in prov:
                raise ValueError("Unverifiable projection provenance")
        if any(int(d.get("season",year))>=year for d in p.fg_advanced.values()):
            raise ValueError("Target-year FanGraphs metrics in inputs")
    schedule=[];ids=set()
    for g in lg.schedule:
        if g.get("deployment") or not g.get("pk") or str(g.get("date",""))[:4]!=str(year):
            raise ValueError("Use target-year schedule with IDs but no observed deployments")
        if g["away"] not in lg.teams or g["home"] not in lg.teams:
            raise ValueError("Unknown scheduled team")
        pk=str(g["pk"])
        if pk in ids:raise ValueError("Duplicate fixture")
        ids.add(pk)
        schedule.append({k:g[k] for k in ("pk","date","away","home","park") if k in g})
    if len(schedule)<100:raise ValueError("At least 100 scored fixtures per season required")
    scores={}
    with (root/item["scores"]).open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            pk=row["pk"]
            if pk in scores:raise ValueError("Duplicate observed game")
            a,h=int(row["away_runs"]),int(row["home_runs"])
            if min(a,h)<0 or a==h:raise ValueError("Invalid final score")
            scores[pk]=(row["away"],row["home"],a,h)
    if set(scores)!=ids:raise ValueError("Observed score IDs must exactly match schedule")
    obs=[]
    for g in schedule:
        a,h,ar,hr=scores[str(g["pk"])]
        if (a,h)!=(g["away"],g["home"]):raise ValueError("Score fixture teams mismatch")
        obs.append((ar,hr))
    actions={k:float(v) for k,v in item["actions"].items()}
    if set(actions)!=set(ACTION_KEYS) or any(not math.isfinite(v) or v<=0 for v in actions.values()):
        raise ValueError("Require positive observed K, BB, HR, BABIP rates and 2B, 3B, SB, CS, GIDP per team-game")
    if any(actions[k]>=1 for k in ("K","BB","HR","BABIP")):
        raise ValueError("Rate targets must be fractions, not percentages")
    return Sample(lg,year,schedule,np.asarray(obs,dtype=float),actions)

def load_manifest(path):
    p=Path(path); m=json.loads(p.read_text())
    train=[load_sample(x,p.parent) for x in m["train"]]
    valid=[load_sample(x,p.parent) for x in m["validation"]]
    if len(train)<2 or not valid or max(x.year for x in train)>=min(x.year for x in valid):
        raise ValueError("At least two earlier training seasons and one strictly later validation season required")
    if len({x.year for x in train+valid})!=len(train)+len(valid):
        raise ValueError("Duplicate sample year")
    return train,valid

def settings_for(base,x):
    x=np.clip(np.asarray(x,float),LOW,HIGH)
    d=dict(zip(NAMES[:7],map(float,x[:7])))
    d.update(steal_mult=base.steal_mult*float(x[7]),
             steal_success_logit=max(-1.,min(1.,base.steal_success_logit+float(x[8]))),
             advance_aggression=min(2.,base.advance_aggression*float(x[9])),
             action_calibration=True,historical_deployment=False,log_pbp=False,log_batted_balls=False)
    return base.copy(**d)

def action_rates(r,n):
    b={}
    for line in r["bat"].values():
        for k,v in line.items():b[k]=b.get(k,0)+v
    pa=b["PA"];bip=b["AB"]-b["K"]-b["HR"]+b["SF"]
    out={k:b[k]/pa for k in ("K","BB","HR")}
    out["BABIP"]=(b["H"]-b["HR"])/max(1,bip)
    out.update({k:b[k]/(2*n) for k in ("2B","3B","SB","CS","GIDP")})
    return out

def score_draws(draws,observed):
    """Marginal empirical CRPS, mean score RMSE and run-environment error."""
    x=np.asarray(draws,float);y=np.asarray(observed,float)
    if x.ndim!=3 or x.shape[1:]!=y.shape or len(x)<2:raise ValueError("Invalid score draws")
    mean=x.mean(axis=0)
    # E|X-y|-0.5 E|X-X'|; sorted form avoids pairwise array allocation.
    ordered=np.sort(x,axis=0);n=len(x)
    coeff=(2*np.arange(n)-n+1).reshape(n,1,1)
    crps=np.mean(np.abs(x-y))-np.mean(np.sum(coeff*ordered,axis=0))/n**2
    return {"crps":float(crps),"rmse":float(np.sqrt(np.mean((mean-y)**2))),
            "mae":float(np.mean(abs(mean-y))),"run_bias":float(mean.mean()-y.mean())}

def evaluate(samples,x,reps,cancelled=lambda:False):
    if reps<2:raise ValueError("Need at least two replicates")
    results=[]
    for sample in samples:
        if cancelled():raise InterruptedError("Calibration cancelled")
        base,_=gui_defaults(sample.league)
        # The same projection/availability mode is used for baseline and candidates.
        s=(base.copy(action_calibration=False,log_pbp=False,log_batted_balls=False,historical_deployment=False)
           if np.array_equal(x,CENTER) else settings_for(base,x))
        draws=[];actions=[]
        for rep in range(reps):
            if cancelled():raise InterruptedError("Calibration cancelled")
            r=simulate_season(sample.league,s,seed=sample.year*1000+rep,
                              schedule=sample.schedule,cancel=cancelled)
            if cancelled():raise InterruptedError("Calibration cancelled")
            if len(r["games"])!=len(sample.schedule):raise RuntimeError("Incomplete simulation")
            draws.append([[g["away_runs"],g["home_runs"]] for g in r["games"]])
            actions.append(action_rates(r,len(sample.schedule)))
        q=score_draws(draws,sample.scores)
        rates={k:float(np.mean([a[k] for a in actions])) for k in ACTION_KEYS}
        q["action_error"]=float(np.mean([((rates[k]-sample.actions[k])/sample.actions[k])**2 for k in ACTION_KEYS]))
        q["rates"]=rates;q["year"]=sample.year
        results.append(q)
    mean={k:float(np.mean([r[k] for r in results])) for k in ("crps","rmse","mae","run_bias","action_error")}
    mean["loss"]=mean["crps"]+.25*mean["rmse"]+.4*float(np.mean([abs(r["run_bias"]) for r in results]))+2*mean["action_error"]
    return {"mean":mean,"seasons":results}

def features(x):
    z=(np.asarray(x)-CENTER)/(HIGH-LOW)
    return np.concatenate((np.ones((*z.shape[:-1],1)),z,z*z),axis=-1)

def surrogate_candidate(points,losses,rng):
    X=features(points);y=np.asarray(losses)
    penalty=np.diag([0.]+[.1]*(X.shape[1]-1))
    beta=np.linalg.solve(X.T@X+penalty,X.T@y)
    pool=rng.uniform(LOW,HIGH,size=(2048,len(NAMES)))
    # Ridge model is a proposal only; it does not replace game simulation.
    rank=np.argsort(features(pool)@beta)
    for i in rank:
        if np.min(np.linalg.norm(np.asarray(points)-pool[i],axis=1))>.05:return pool[i]
    return pool[rank[0]]

def fit(train,valid,*,candidates=16,reps=3,seed=57,progress=lambda a,b,m:None,cancelled=lambda:False,method='ridge'):
    if not 8<=candidates<=200 or not 2<=reps<=50:raise ValueError("Candidates 8–200, replicates 2–50")
    if len(train)<2 or not valid or max(x.year for x in train)>=min(x.year for x in valid):
        raise ValueError("Chronological split required")
    bases=[gui_defaults(sample.league)[0].to_dict() for sample in train+valid]
    if any(b!=bases[0] for b in bases[1:]):
        raise ValueError("Use the same recommended forecast/statistics mode for all samples")
    if method=="bayesian":
        from .bayes_search import search
        points,scores,best,final_reps=search(train,candidates,reps,seed,progress,cancelled,evaluate,CENTER,LOW,HIGH)
        total=candidates+6
    elif method=="ridge":
        rng=np.random.default_rng(seed);points=[];scores=[]
        for i in range(candidates):
            if cancelled():raise InterruptedError("Calibration cancelled")
            x=CENTER.copy() if i==0 else (rng.uniform(LOW,HIGH) if i<max(7,candidates//2) else surrogate_candidate(points,[s["mean"]["loss"] for s in scores],rng))
            progress(i,candidates+2,f"Training candidate {i+1}/{candidates}")
            scores.append(evaluate(train,x,reps,cancelled));points.append(x)
        best=min(range(len(scores)),key=lambda i:scores[i]["mean"]["loss"]+.025*float(np.sum(((points[i]-CENTER)/(HIGH-LOW))**2)))
        final_reps=reps
        total=candidates+2
    else:raise ValueError("Unknown optimization method")
    progress(total-2,total,"Evaluating baseline on later seasons")
    vb=evaluate(valid,CENTER,final_reps,cancelled)
    progress(total-1,total,"Evaluating locked candidate on later seasons")
    vc=evaluate(valid,points[best],final_reps,cancelled)
    a,b=vb["mean"],vc["mean"]
    accepted=bool(best!=0 and b["crps"]<a["crps"] and b["rmse"]<a["rmse"]
                  and b["action_error"]<=a["action_error"]*1.10+1e-6)
    progress(total,total,"Calibration complete")
    return {"format":"bbsim-score-calibration-1","accepted":accepted,
            "weights":dict(zip(NAMES,map(float,points[best]))),
            "train_years":[x.year for x in train],"validation_years":[x.year for x in valid],
            "candidates":candidates,"replicates":reps,"evaluation_replicates":final_reps,"method":method,"seed":seed,"base_settings":bases[0],
            "train_baseline":scores[0],"train_candidate":scores[best],
            "validation_baseline":vb,"validation_candidate":vc,
            "candidate_trace":[{"weights":dict(zip(NAMES,map(float,p))),"loss":s["mean"]["loss"]} for p,s in zip(points,scores)]}

def apply_report(base,report):
    if report.get("format")!="bbsim-score-calibration-1" or report.get("accepted") is not True:
        raise ValueError("Only a report that passed the validation gate can be applied")
    if report.get("base_settings")!=base.to_dict():raise ValueError("Report was trained for a different base configuration")
    if set(report["weights"])!=set(NAMES):raise ValueError("Incorrect weights")
    x=np.array([report["weights"][k] for k in NAMES],float)
    if not np.all(np.isfinite(x)) or np.any(x<LOW) or np.any(x>HIGH):raise ValueError("Invalid learned weights")
    return settings_for(base,x)

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True);p.add_argument("--output",required=True)
    p.add_argument("--candidates",type=int,default=16);p.add_argument("--reps",type=int,default=3)
    p.add_argument("--method",choices=["ridge","bayesian"],default="bayesian")
    a=p.parse_args();train,valid=load_manifest(a.manifest)
    report=fit(train,valid,candidates=a.candidates,reps=a.reps,method=a.method,progress=lambda i,n,m:print(m,flush=True))
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Validation gate:","PASS" if report["accepted"] else "FAIL (keep baseline)")
if __name__=="__main__":main()

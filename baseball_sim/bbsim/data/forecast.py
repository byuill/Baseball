"""Chronological player forecasts from historical MLB counts, never future stats.

Select decay, regression and age correction on rolling historical folds. Forecasts
are stored as ordinary projected count lines, preserving original observed counts.
Age effects are estimated from returning players (survivorship is a limitation).
"""
from __future__ import annotations
import datetime as dt
import math
from collections import defaultdict
import numpy as np
from . import sources
from .build import _counts, _add, BAT_MAP, PIT_MAP
from ..model.depth import build_all_depth

OUTCOMES=("K","BB","HBP","HR","BABIP")
GRID_DECAY=(.5,.7,.85,1.)
GRID_REG=(0.,50.,150.,350.,700.)
MIN_EXPOSURE=50

def age_in(birth, year):
    try:
        d=dt.date.fromisoformat(birth)
        t=dt.date(year,7,1)
        return t.year-d.year-((t.month,t.day)<(d.month,d.day))
    except (TypeError,ValueError):
        return None

def load_history(cutoff, first=2017):
    hist={"bat":{},"pit":{}}
    births={}
    for year in range(first,cutoff+1):
        if year==2020: continue  # shortened season not comparable for exposure
        for p in sources.players(year):
            if p.get("birthDate"): births[p["id"]]=p["birthDate"]
        for kind,group,mapping in (("bat","hitting",BAT_MAP),("pit","pitching",PIT_MAP)):
            data=defaultdict(dict)
            for row in sources.season_stats(group,year):
                _add(data[row["player"]["id"]],_counts(row["stat"],mapping,1.))
            hist[kind][year]=dict(data)
    return hist,births

def exposure(c,kind,key):
    n=c.get("PA" if kind=="bat" else "BF",0)
    if key=="BABIP":
        return max(0,c.get("AB",0)-c.get("K",0)-c.get("HR",0)+c.get("SF",0))
    return max(0,n)

def events(c,key):
    return c.get("H",0)-c.get("HR",0) if key=="BABIP" else c.get(key,0)

def league_rate(hist,kind,key,year):
    rows=hist[year].values()
    n=sum(exposure(c,kind,key) for c in rows)
    return sum(events(c,key) for c in rows)/n if n else .01

def prior_years(hist,target):
    return sorted((y for y in hist if y<target),reverse=True)[:3]

def pooled(hist,kind,key,target,decay):
    years=prior_years(hist,target)
    if not years: raise ValueError("no training years")
    lg=league_rate(hist,kind,key,years[0])
    out=defaultdict(lambda:[0.,0.])
    for j,y in enumerate(years):
        w=decay**j
        for pid,c in hist[y].items():
            n=exposure(c,kind,key)
            k=events(c,key)
            if n>0 and 0<=k<=n:
                out[pid][0]+=w*k; out[pid][1]+=w*n
    return out,lg

def age_features(age):
    if age is None or not 18<=age<=48: return np.zeros(3)
    return np.array([1.,min(max(age-27,-8),12)/10.,max(age-30,0)/10.])

def fit_age(hist,births,kind,key,cutoff,decay,reg):
    """Fit one-year residual age effect using only target years <= cutoff."""
    xx=[]; yy=[]; ww=[]
    for y in sorted(hist):
        if y>cutoff or len(prior_years(hist,y))<3 or y-1 not in hist: continue
        pool,lg=pooled(hist,kind,key,y,decay)
        for pid,c in hist[y].items():
            k,n=pool.get(pid,(0,0)); m=exposure(c,kind,key)
            age=age_in(births.get(pid),y)
            if n<MIN_EXPOSURE or m<MIN_EXPOSURE or age is None: continue
            pred=(k+reg*lg)/(n+reg)
            xx.append(age_features(age)); yy.append(events(c,key)/m-pred)
            ww.append(min(m,600)/300)
    if len(xx)<100: return np.zeros(3)
    X=np.asarray(xx); w=np.asarray(ww); y=np.asarray(yy)
    return np.linalg.solve(X.T@(w[:,None]*X)+np.diag([100.,200.,200.]), X.T@(w*y))

def train(hist,births,kind,cutoff):
    """Tune on 2023–cutoff rolling folds, each age fit ends before its fold."""
    folds=[y for y in sorted(hist) if y<=cutoff and y>=cutoff-2
           and len(prior_years(hist,y))>=3 and y-1 in hist]
    if len(folds)<2:
        # The shortened 2020 season breaks the 2023 rolling window. Extend
        # backwards, never forwards, to obtain sufficient eligible folds.
        folds=[y for y in sorted(hist) if y<=cutoff and len(prior_years(hist,y))>=3 and y-1 in hist][-3:]
    if len(folds)<2: raise ValueError("need at least two chronological tuning folds")
    params={}
    for key in OUTCOMES:
        best=None
        # Pick decay/regression first, then assess age effect on the same rolling folds.
        for decay in GRID_DECAY:
            pools={y:pooled(hist,kind,key,y,decay) for y in folds}
            for reg in GRID_REG:
                loss=weight=0.
                for y in folds:
                    pool,lg=pools[y]
                    for pid,c in hist[y].items():
                        k,n=pool.get(pid,(0,0)); m=exposure(c,kind,key)
                        if n<MIN_EXPOSURE or m<MIN_EXPOSURE: continue
                        p=(k+reg*lg)/(n+reg)
                        loss+=m*(p-events(c,key)/m)**2;weight+=m
                if weight and (best is None or loss/weight<best[0]): best=(loss/weight,decay,reg)
        if best is None: raise ValueError(f"no calibration cohort for {kind}/{key}")
        base,decay,reg=best; loss=weight=0.
        for y in folds:
            coef=fit_age(hist,births,kind,key,y-1,decay,reg)
            pool,lg=pooled(hist,kind,key,y,decay)
            for pid,c in hist[y].items():
                k,n=pool.get(pid,(0,0)); m=exposure(c,kind,key)
                if n<MIN_EXPOSURE or m<MIN_EXPOSURE: continue
                p=np.clip((k+reg*lg)/(n+reg)+np.clip(age_features(age_in(births.get(pid),y))@coef,-.04,.04),.0001,.95)
                loss+=m*(p-events(c,key)/m)**2;weight+=m
        age_mse=loss/weight
        use_age=age_mse<base
        coef=fit_age(hist,births,kind,key,cutoff,decay,reg) if use_age else np.zeros(3)
        params[key]={"decay":decay,"regression":reg,"age_coefficients":coef.tolist(),
                     "age_selected":bool(use_age),"cv_rmse":math.sqrt(min(base,age_mse)),
                     "no_age_cv_rmse":math.sqrt(base),"age_cv_rmse":math.sqrt(age_mse),"folds":folds}
    return params

def playing_time(hist,pid,kind,target):
    # Missing prior season is zero exposure, not silently ignored. No future roster usage.
    years=prior_years(hist,target)
    weights=(.60,.27,.13)[:len(years)]
    vals=[hist[y].get(pid,{}) for y in years]
    nkey="PA" if kind=="bat" else "BF"
    n=sum(w*c.get(nkey,0) for w,c in zip(weights,vals))/sum(weights)
    g=sum(w*c.get("G",0) for w,c in zip(weights,vals))/sum(weights)
    gs=sum(w*c.get("GS",0) for w,c in zip(weights,vals))/sum(weights)
    # modest opportunity floor for a rostered rookie; not an MLB-equivalent estimate
    return {"n":max(40.,min(750. if kind=="bat" else 900.,n)),
            "G":max(8.,min(150. if kind=="bat" else 75.,g)),
            "GS":max(0.,min(32.,gs))}

def make_line(hist,kind,pid,target,birth,params,pools,lg):
    pt=playing_time(hist,pid,kind,target); n=pt["n"]
    rates={}
    for key,q in params.items():
        pool,prior=pools[key]; k,m=pool.get(pid,(0.,0.)); reg=q["regression"]
        p=(k+reg*prior)/(m+reg) if m+reg>0 else prior
        p+=np.clip(age_features(age_in(birth,target))@np.asarray(q["age_coefficients"]),-.04,.04)
        rates[key]=float(np.clip(p,.0001,.85))
    tot=sum(rates[k] for k in OUTCOMES[:4])
    if tot>.9:
        for k in OUTCOMES[:4]: rates[k]*=.9/tot
    row={k:n*rates[k] for k in OUTCOMES[:4]}
    row["G"]=pt["G"]
    bip=n-sum(row[k] for k in OUTCOMES[:4])
    nh=bip*rates["BABIP"];row["H"]=nh+row["HR"]
    if kind=="bat":
        # Keep consistent counting statistics; estimate hit mix and other rates from latest history.
        c=hist[max(y for y in hist if y<target)].get(pid,{})
        old_n=max(c.get("PA",0),1); old_nh=max(c.get("H",0)-c.get("HR",0),0)
        x2=(c.get("2B",0)+100*lg.get("x2b",.23))/(old_nh+100)
        x3=(c.get("3B",0)+100*lg.get("x3b",.02))/(old_nh+100)
        row.update(PA=n,AB=n-row["BB"]-row["HBP"],SF=0.,SH=0.,IBB=0.,
                   SB=n*(c.get("SB",0)+100*lg.get("sb_att_pa",.045)*lg.get("sb_succ",.78))/(old_n+100),
                   CS=n*(c.get("CS",0)+100*lg.get("sb_att_pa",.045)*(1-lg.get("sb_succ",.78)))/(old_n+100))
        row["2B"]=nh*x2;row["3B"]=nh*x3;row["1B"]=nh-row["2B"]-row["3B"]
    else:
        row.update(BF=n,GS=min(pt["GS"],pt["G"]),IP=(n-row["H"]-row["BB"]-row["HBP"])/3.)
    return {k:round(float(v),6) for k,v in row.items()}

def attach_forecasts(lg,target,first=2017):
    cutoff=target-1
    if max(lg.meta.get("stats_seasons",[cutoff]))>cutoff: raise ValueError("league contains future player statistics")
    hist,births=load_history(cutoff,first)
    report={}
    for kind in ("bat","pit"):
        h=hist[kind]; params=train(h,births,kind,cutoff)
        pools={k:pooled(h,kind,k,target,q["decay"]) for k,q in params.items()}
        count=0
        for p in lg.players.values():
            if p.synthetic or (kind=="bat" and p.pos=="P" and not p.pa) or (kind=="pit" and not p.is_pitcher and not p.bf): continue
            if p.proj.get(kind): continue  # preserve existing archived/user projections
            p.proj[kind]=make_line(h,kind,p.id,target,births.get(p.id),params,pools,lg.lg)
            p.proj["system"]="historical_forecast"
            p.proj["team"]=lg.team_of(p.id) or p.orig_team or ""
            p.proj.setdefault("provenance",{})[kind]={"target":target,"through":cutoff,"system":"historical_forecast"}
            age=age_in(births.get(p.id),target)
            if age is not None:p.age=age
            count+=1
        report[kind]={"players":count,"parameters":params}
    lg.meta["historical_forecast"]={"target":target,"through":cutoff,"first":first,"models":report}
    build_all_depth(lg,only_auto=True)
    return report

def main():
    import argparse,json
    from pathlib import Path
    from ..model.league import League
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--league",required=True);a.add_argument("--output",required=True)
    a.add_argument("--target",type=int,required=True)
    args=a.parse_args()
    if Path(args.league).resolve()==Path(args.output).resolve():a.error("choose a new output")
    lg=League.load(args.league);report=attach_forecasts(lg,args.target)
    lg.save(args.output);print(json.dumps(report,indent=2))
if __name__=="__main__":main()

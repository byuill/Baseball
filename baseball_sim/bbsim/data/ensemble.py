"""Chronological, nonnegative ensemble weights for player forecast rates.

CSV rows: year,kind,pid,outcome,exposure,observed,<named forecast systems>.
Each row is a preseason prediction paired with subsequent observations.
Publication provenance must be verified by the operator. Fit on earlier years
and accept a model only if it beats the equal-weight ensemble on a later year.
"""
from __future__ import annotations
import csv,json,math
from pathlib import Path
import numpy as np

OUTCOMES=("K","BB","HBP","HR","BABIP")
def simplex(v):
    u=np.sort(v)[::-1]; css=np.cumsum(u)-1
    rho=np.flatnonzero(u-css/np.arange(1,len(u)+1)>0)[-1]
    return np.maximum(v-css[rho]/(rho+1),0)

def fit_weights(X,y,w,penalty=.002):
    X,y,w=np.asarray(X,float),np.asarray(y,float),np.asarray(w,float)
    if X.ndim!=2 or len(X)!=len(y) or len(y)!=len(w) or not len(y) or np.any(w<=0):
        raise ValueError("Invalid training arrays")
    if not all(np.isfinite(a).all() for a in (X,y,w)) or np.any((X<0)|(X>1)) or np.any((y<0)|(y>1)):
        raise ValueError("Rates must be finite fractions")
    w=w/w.sum();center=np.full(X.shape[1],1/X.shape[1]);b=center.copy()
    gram=X.T@(w[:,None]*X)+penalty*np.eye(X.shape[1])
    rhs=X.T@(w*y)+penalty*center
    step=1/max(np.linalg.eigvalsh(gram)[-1],1e-8)
    for _ in range(2000):
        nxt=simplex(b-step*(gram@b-rhs))
        if np.max(abs(nxt-b))<1e-10:break
        b=nxt
    return nxt

def fit_archive(rows,systems,validation_year):
    if len(set(systems))!=len(systems) or len(systems)<2:raise ValueError("Need distinct forecast systems")
    if any(int(r["year"])>validation_year for r in rows):raise ValueError("Future rows in calibration")
    seen=set();report={}
    for r in rows:
        key=tuple(r[k] for k in ("year","kind","pid","outcome"))
        if key in seen:raise ValueError("Duplicate forecast observation")
        seen.add(key)
    for kind in ("bat","pit"):
        for outcome in OUTCOMES:
            sub=[r for r in rows if r["kind"]==kind and r["outcome"]==outcome and all(r.get(s) not in ("",None) for s in systems)]
            train=[r for r in sub if int(r["year"])<validation_year];val=[r for r in sub if int(r["year"])==validation_year]
            if len(train)<100 or len(val)<30 or len({r["year"] for r in train})<2:continue
            def arrays(a):
                return (np.array([[float(r[s]) for s in systems] for r in a]),np.array([float(r["observed"]) for r in a]),np.array([float(r["exposure"]) for r in a]))
            X,y,w=arrays(train);b=fit_weights(X,y,w)
            V,z,q=arrays(val)
            if not all(np.isfinite(a).all() for a in (V,z,q)) or np.any(q<=0) or np.any((V<0)|(V>1)) or np.any((z<0)|(z>1)):raise ValueError("Invalid validation observations")
            rmse=lambda p:float(np.sqrt(np.average((p-z)**2,weights=q)))
            base,learned=rmse(V.mean(axis=1)),rmse(V@b)
            report[kind+"/"+outcome]={"weights":dict(zip(systems,b.tolist())),"accepted":learned<base,"equal_rmse":base,"learned_rmse":learned,"train_n":len(train),"validation_n":len(val)}
    return {"format":"bbsim-ensemble-1","through":validation_year,"systems":systems,"models":report}

def combine_rate(values,model):
    """Missing systems renormalize; rejected fits use equal available weights."""
    w=model.get("weights",{}) if model.get("accepted") else {}
    use={k:float(v) for k,v in values.items() if v is not None and math.isfinite(v) and 0<=v<=1}
    if not use:return None
    weights={k:max(0.,float(w.get(k,0.))) for k in use}
    n=sum(weights.values())
    return sum(use[k]*weights[k] for k in use)/n if n>0 else sum(use.values())/len(use)

def blend_lines(lines,kind,report):
    """Blend count lines with outcome-specific rates and reconcile hit counts."""
    nkey="PA" if kind=="bat" else "BF"
    valid={k:c for k,c in lines.items() if c.get(nkey,0)>0}
    if not valid:raise ValueError("No valid forecast exposure")
    n=float(np.mean([c[nkey] for c in valid.values()]))
    fields=set.intersection(*(set(c) for c in valid.values()))
    out={k:float(np.mean([c[k] for c in valid.values()])) for k in fields}
    out[nkey]=n
    rates={}
    for key in OUTCOMES:
        vals={}
        for system,c in valid.items():
            den=c[nkey] if key!="BABIP" else c.get("AB",c[nkey]-c.get("BB",0)-c.get("HBP",0))-c.get("K",0)-c.get("HR",0)+c.get("SF",0)
            num=c.get(key) if key!="BABIP" else c.get("H",0)-c.get("HR",0)
            if den>0 and num is not None:vals[system]=num/den
        rate=combine_rate(vals,report.get("models",{}).get(kind+"/"+key,{}))
        rates[key]=rate if rate is not None else {"K":.22,"BB":.08,"HBP":.011,"HR":.03,"BABIP":.29}[key]
    babip=rates.pop("BABIP")
    scale=max(1.,sum(rates.values())/.95)
    for k in rates:out[k]=n*rates[k]/scale
    bip=n-sum(out[k] for k in rates)
    nh=bip*babip;out["H"]=nh+out["HR"]
    if kind=="bat":
        out.update(AB=n-out["BB"]-out["HBP"],SF=0.,SH=0.,IBB=min(out.get("IBB",0),out["BB"]))
        x2=max(0.,out.get("2B",0));x3=max(0.,out.get("3B",0));den=max(1.,x2+x3,nh)
        out["2B"]=nh*x2/den;out["3B"]=nh*x3/den;out["1B"]=nh-out["2B"]-out["3B"]
    else:out["IP"]=max(0.,(n-out["H"]-out["BB"]-out["HBP"])/3)
    return out

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--csv",required=True);p.add_argument("--systems",nargs="+",required=True)
    p.add_argument("--validation-year",type=int,required=True);p.add_argument("--output",required=True)
    a=p.parse_args()
    with Path(a.csv).open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    report=fit_archive(rows,a.systems,a.validation_year)
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()

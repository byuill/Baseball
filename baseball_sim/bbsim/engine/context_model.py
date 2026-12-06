"""Optional regularized logistic probability corrections for eligible game actions.

Train with chronological CSV rows: year,action,baseline,success,outs,inning,
margin,speed,arm,hard. Baseline is the unmodified engine probability for the
same eligible opportunity. Features must be observable before that action.
"""
from __future__ import annotations
import math,csv,json
from pathlib import Path
import numpy as np
ACTIONS=("steal_attempt","steal_success","advance","double_play")
FEATURES=("outs","inning","margin","speed","arm","hard")
def vector(outs=0,inning=1,margin=0,speed=0,arm=0,hard=0):
    return np.array([1.,outs/2.,min(inning,12)/9.,np.clip(margin,-6,6)/6.,
                     np.clip(speed,-3,3)/3.,np.clip(arm,-3,3)/3.,float(hard)])
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-30,30)))
def logit(p):
    p=np.clip(p,.0001,.9999);return np.log(p/(1-p))
def fit_rows(rows,validation_year):
    if any(int(r["year"])>validation_year for r in rows):raise ValueError("Future observations")
    models={}
    for action in ACTIONS:
        train=[r for r in rows if r["action"]==action and int(r["year"])<validation_year]
        valid=[r for r in rows if r["action"]==action and int(r["year"])==validation_year]
        if len(train)<300 or len(valid)<100 or len({r["year"] for r in train})<2:continue
        def arrays(a):
            X=np.array([vector(**{k:float(r[k]) for k in FEATURES}) for r in a])
            p=np.array([float(r["baseline"]) for r in a]);y=np.array([float(r["success"]) for r in a])
            if not all(np.isfinite(t).all() for t in (X,p,y)) or np.any((p<=0)|(p>=1)) or not np.all((y==0)|(y==1)):
                raise ValueError("Invalid eligible action rows")
            return X,p,y
        X,p,y=arrays(train);b=np.zeros(X.shape[1]);ridge=10.
        for _ in range(30):
            pred=sigmoid(logit(p)+X@b)
            grad=X.T@(pred-y)+ridge*b
            H=X.T@((pred*(1-pred))[:,None]*X)+ridge*np.eye(len(b))
            step=np.linalg.solve(H,grad);b-=step
            if np.linalg.norm(step)<1e-7:break
        V,q,z=arrays(valid);pred=sigmoid(logit(q)+np.clip(V@b,-.7,.7))
        loss=lambda p:float(-np.mean(z*np.log(np.clip(p,1e-8,1))+(1-z)*np.log(np.clip(1-p,1e-8,1))))
        old,new=loss(q),loss(pred)
        models[action]={"coef":b.tolist(),"accepted":new<old,"baseline_logloss":old,"logloss":new,"n_train":len(train),"n_validation":len(valid)}
    return {"format":"bbsim-context-1","through":validation_year,"models":models}
def correction(report,action,p,**features):
    model=report.get("models",{}).get(action,{})
    if not model.get("accepted") or not 0<p<1:return p
    b=np.asarray(model.get("coef",[]),float)
    if b.shape!=(7,) or not np.isfinite(b).all():return p
    return float(sigmoid(logit(p)+np.clip(vector(**features)@b,-.7,.7)))
def attach(lg,report):
    if report.get("format")!="bbsim-context-1" or int(report["through"])>=lg.season:
        raise ValueError("Context model must be validated before target year")
    lg.meta["context_model"]=report
def main():
    import argparse
    from ..model.league import League
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--csv",required=True);p.add_argument("--validation-year",required=True,type=int)
    p.add_argument("--league",required=True);p.add_argument("--output",required=True)
    a=p.parse_args()
    if Path(a.league).resolve()==Path(a.output).resolve():p.error("choose new output")
    with Path(a.csv).open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    lg=League.load(a.league);report=fit_rows(rows,a.validation_year);attach(lg,report);lg.save(a.output)
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()

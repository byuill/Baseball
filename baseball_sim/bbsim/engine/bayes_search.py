"""Noise-aware Gaussian-process lower-confidence-bound optimizer.

Use a local design and successive replication on earlier seasons. Keep the
later validation sample out of candidate generation and selection.
"""
from __future__ import annotations
import numpy as np

def kernel(a,b,length=.45):
    d=np.sum(((a[:,None,:]-b[None,:,:])/length)**2,axis=2)
    return np.exp(-.5*d)

def propose(points,losses,rng,low,high,noise=None):
    low,high=np.asarray(low),np.asarray(high)
    X=(np.asarray(points)-low)/(high-low);y=np.asarray(losses,float)
    y0=y.mean();scale=max(y.std(),.001);z=(y-y0)/scale
    noise=np.full(len(y),.05) if noise is None else np.clip(np.asarray(noise)/scale**2,1e-5,2.)
    K=kernel(X,X)+np.diag(noise+1e-6)
    L=np.linalg.cholesky(K)
    alpha=np.linalg.solve(L.T,np.linalg.solve(L,z))
    pool=rng.uniform(0,1,(2048,len(low)))
    best=X[np.argmin(y)];pool[:1024]=np.clip(best+rng.normal(0,.15,(1024,len(low))),0,1)
    cross=kernel(X,pool)
    mean=cross.T@alpha
    sd=np.sqrt(np.maximum(1e-9,1-np.sum(np.linalg.solve(L,cross)**2,axis=0)))
    score=mean-1.5*sd
    score[np.min(np.linalg.norm(X[:,None,:]-pool[None,:,:],axis=2),axis=0)<.025]=np.inf
    return low+(high-low)*pool[np.argmin(score)]

def search(train,candidates,reps,seed,progress,cancelled,evaluate,center,low,high):
    rng=np.random.default_rng(seed);points=[];scores=[]
    # Half-width search around existing calibration; paired axis perturbations
    # provide an initial sensitivity screen before multivariate GP proposals.
    low=center+.5*(low-center);high=center+.5*(high-center)
    for i in range(candidates):
        if cancelled():raise InterruptedError("Calibration cancelled")
        if i==0:x=center.copy()
        elif i<=2*len(center):
            j=(i-1)//2;x=center.copy();x[j]=low[j] if i%2 else high[j]
        else:x=propose(points,[s["mean"]["loss"] for s in scores],rng,low,high)
        progress(i,candidates+5,f"Bayesian candidate {i+1}/{candidates}")
        scores.append(evaluate(train,x,reps,cancelled));points.append(x)
    rank=lambda i:scores[i]["mean"]["loss"]+.025*float(np.sum(((points[i]-center)/(high-low))**2))
    shortlist=list(dict.fromkeys([0]+sorted(range(len(points)),key=rank)[:3]))
    # Compare shortlisted candidates with a larger common-seed sample.
    refined_reps=min(50,max(reps+2,2*reps))
    for j,i in enumerate(shortlist):
        progress(candidates+j,candidates+5,f"Refining candidate {i} with {refined_reps} replicates")
        scores[i]=evaluate(train,points[i],refined_reps,cancelled)
    best=min(shortlist,key=rank)
    return points,scores,best,refined_reps

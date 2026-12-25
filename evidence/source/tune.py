"""Exploratory post-analysis. Optimize the constant cutoff using calibration only."""
from evaluate import thresholds,select,cal,avg,design
import numpy as np,pandas as pd
from scipy.special import betainc
from scipy.stats import binom
from pathlib import Path
def optimize(T,K,u):
    # u = calibration reward proxies in order of descending score.
    n=len(u)
    p=np.arange(1,n)/n
    # E min(Bin(T,p),K)
    # Truncated first moment + upper tail (continuous in p).
    high=K*betainc(K,T-K+1,p)
    if K>1: high+=T*p*betainc(T-K+1,K-1,1-p)
    high=np.clip(high,0,K)
    cs=np.cumsum(u)
    vals=high*(cs[:-1]/np.arange(1,n))+(K-high)*(cs[-1]-cs[:-1])/np.arange(n-1,0,-1)
    i=np.argmax(vals)
    assert np.isclose(high[i],np.sum(binom.sf(np.arange(K),T,p[i])))
    assert vals[i]>=K*np.mean(u)-1e-8
    return i+1, 1.e5*vals[i]/T
def main():
    with np.load('private/eval.npz') as data:
        z,y,p,m0,m1,dr=[data[k] for k in ['z','y','p','m0','m1','dr']]
    rng=np.random.default_rng(81507);jitter=rng.uniform(-1e-12,1e-12,len(z))
    p=np.clip(p,.02,.98)
    psi=m1-m0+z*(y-m1)/p-(1-z)*(y-m0)/(1-p)
    r=[]
    for T,K in design:
        N=(len(psi[cal:])//T)*T
        w=psi[cal:cal+N].reshape(-1,T)
        for tag,s in [('dr',dr),('risk',m1),('difference',m1-m0)]:
            s=s+jitter; ix=np.argsort(s[:cal])[::-1];desc=s[ix]
            x=s[cal:cal+N].reshape(-1,T)
            c=thresholds(desc[::-1],T,K)[0]
            dp=select(x,c,K)
            for obj,target in [('score',desc),('aipw',psi[ix])]:
                i,val=optimize(T,K,target)
                cut=np.full_like(c,(desc[i-1]+desc[i])/2)
                assert np.sum(desc>cut[T,K])==i
                cut[:,0]=np.inf
                for b in range(1,K+1): cut[b,b]=-np.inf
                fix=select(x,cut,K)
                d=dp.astype(float)-fix
                diff=avg(1.e5*np.mean(d*w,axis=1))
                r.append(dict(horizon=T,slots=K,score=tag,objective=obj,accept=i/cal,cut=cut[T,K],cal_target=val,
                            fixed=1.e5*np.mean(fix*w),dp=1.e5*np.mean(dp*w),disagreement=np.abs(d).mean(),**diff))
    print(pd.DataFrame(r).round(6).to_string(index=False))
    pd.DataFrame(r).to_csv('results/tuned.csv',index=False)
if __name__=='__main__':main()

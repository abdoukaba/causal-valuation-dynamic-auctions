"""Finite-horizon offline policy evaluation. Run after fit.py."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
import json
out=Path('results')
design=[(20,4),(5,1),(100,20),(500,100),(20,2),(20,10)]
methods=('dr','risk','difference')
rng=np.random.default_rng(81507)
cal=1000000
def thresholds(grid,T,K):
    """grid is the sorted independent calibration distribution of scores."""
    n=len(grid)
    tail=np.r_[np.cumsum(grid[::-1])[::-1],0.]
    mean=tail[0]/n
    value=np.full((T+1,K+1),np.nan)
    cut=np.full_like(value,np.inf)
    value[:,0]=0
    for t in range(1,T+1):
        m=min(t-1,K)
        if t<=K:
            value[t,t]=t*mean
            cut[t,t]=-np.inf
        if not m:continue
        scale=value[t-1,1:m+1]-value[t-1,:m]
        cut[t,1:m+1]=scale
        j=np.searchsorted(grid,scale,side='right')
        value[t,1:m+1]=value[t-1,1:m+1]+(tail[j]-scale*(n-j))/n
        assert np.all(np.diff(scale)<=1e-10)
    return cut,value

def bench():
    grid=np.array([-.8,-.25,-.1,.01,.3,1.7])
    c,v=thresholds(grid,15,12)
    for t in range(1,16):
        for b in range(1,min(12,t-1)+1):
            assert abs(v[t,b]-np.maximum(v[t-1,b],grid+v[t-1,b-1]).mean())<1.e-12
    assert np.isclose(v[2,1],(grid.mean()+np.maximum(grid-grid.mean(),0).mean()))
def rank_cut(grid,T,K,pacing):
    cuts=np.full((T+1,K+1),np.inf)
    for t in range(1,T+1):
        b=np.arange(1,min(t,K+1))
        if t<=K:cuts[t,t]=-np.inf
        q=b/t if pacing else np.full(len(b),K/T)
        if len(b):
            ix=np.clip(np.rint(len(grid)*(1-q)).astype(int),0,len(grid)-1)
            cuts[t,b]=grid[ix]
    return cuts
def select(x,cut,K):
    batches,T=x.shape
    b=np.full(batches,K,dtype=np.int32)
    y=np.zeros_like(x,dtype=bool)
    for j in range(T):
        y[:,j]=x[:,j]>cut[T-j,b]
        b-=y[:,j]
    assert np.all(y.sum(1)==K)
    return y
def avg(x):
    m=x.mean();se=x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=m,se=se,lo=m-1.959963985*se,hi=m+1.959963985*se)
def main():
    bench()
    with np.load('private/eval.npz') as data:
        z,y,p,m0,m1,dr,ep=[data[k] for k in ['z','y','p','m0','m1','dr','pbar']]
    assert len(z)==6979592
    jitter=rng.uniform(-1e-12,1e-12,len(z))
    scores=dict(dr=dr+jitter,risk=m1+jitter,difference=m1-m0+jitter)
    sy=[]
    for arm in [0,1]:
        a=y[cal:][z[cal:]==arm]
        sy.append([a.mean(),a.var(ddof=1)/len(a)])
    p=p[cal:];m0=m0[cal:];m1=m1[cal:];z=z[cal:];y=y[cal:]
    def aug(prob):
        return m1-m0+z*(y-m1)/prob-(1-z)*(y-m0)/(1-prob)
    pc=np.clip(p,.02,.98)
    weights={'aipw':aug(pc),'constant':aug(ep),'ipw':z*y/pc-(1-z)*y/(1-pc),'raw':z*y/ep-(1-z)*y/(1-ep)}
    stats={'n':len(z),'ep':float(ep),'pmin':p.min(),'pmax':p.max(),'pmean':p.mean(),'clipped':int((p!=pc).sum()),
           'conversion_raw':1e5*(sy[1][0]-sy[0][0]),'conversion_raw_se':1e5*np.sqrt(sy[0][1]+sy[1][1]),
           'all_assign':{k:avg(1e5*u) for k,u in weights.items()}}
    stat=pd.DataFrame(dict(prop=p,eligible=z,y=y)).groupby(pd.qcut(p,10,duplicates='drop'),observed=True).agg(n=('y','size'),pred=('prop','mean'),actual=('eligible','mean'),outcome=('y','mean'))
    stat.to_csv(out/'propensity.csv',index=False)
    (out/'diagnostics.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats,flush=True)
    records=[]; pairs=[]; curve=[]; audit=[]
    for T,K in design:
        B=len(p)//T; n=B*T; freq=K/T
        vals={k:{} for k in weights}
        def log(name,mask):
            for key,psi in weights.items():
                target=(psi[:n].reshape(B,T)*mask).mean(axis=1)*1e5
                vals[key][name]=target
                records.append(dict(horizon=T,slots=K,blocks=B,n=n,policy=name,estimator=key,**avg(target)))
        log('uniform',freq)
        for tag in methods:
            s=scores[tag];grid=np.sort(s[:cal])
            x=s[cal:cal+n].reshape(B,T)
            cut,value=thresholds(grid,T,K)
            if T==20 and K==4:
                for t in range(2,T+1):
                    for k in range(1,min(t,K+1)):
                        curve.append(dict(score=tag,left=t,slots=k,cut=cut[t,k],take_share=np.mean(grid>cut[t,k]),remaining_share=k/t))
            dyn=select(x,cut,K)
            log(tag+'_dp',dyn)
            fixed=select(x,rank_cut(grid,T,K,False),K)
            log(tag+'_fixed',fixed)
            pace=select(x,rank_cut(grid,T,K,True),K)
            log(tag+'_pace',pace)
            idx=np.argpartition(x,T-K,axis=1)[:,-K:]
            batch=np.zeros_like(x,dtype=bool)
            np.put_along_axis(batch,idx,True,axis=1)
            assert np.all(batch.sum(1)==K)
            log(tag+'_batch',batch)
            audit.append(dict(horizon=T,slots=K,score=tag,model_value=value[T,K]*1e5/T,
                         dp_score=1e5*np.mean(x*dyn),fixed_score=1e5*np.mean(x*fixed),pace_score=1e5*np.mean(x*pace),
                         batch_score=1e5*np.mean(x*batch),swap_fixed=(dyn!=fixed).mean()/2,swap_pace=(dyn!=pace).mean()/2))
        tests=[('dr_dp',b) for b in ['dr_fixed','dr_pace','risk_dp','difference_dp','uniform','dr_batch']]
        tests.extend([(m+'_dp',m+'_'+b) for m in ['risk','difference'] for b in ['fixed','pace','batch']])
        tests.extend([('risk_dp','uniform'),('dr_pace','dr_fixed'),('risk_pace','risk_fixed')])
        for a,b in tests:
            for est,v in vals.items():
                diff=v[a]-v[b]
                vals0=avg(diff)
                pairs.append(dict(horizon=T,slots=K,n=n,policy=a,comparator=b,estimator=est,**vals0,
                    p=2*norm.sf(abs(vals0['mean']/vals0['se'])) if vals0['se'] else float('nan')))
        print('Completed',T,K,flush=True)
    for name,r in [('policies',records),('contrasts',pairs),('thresholds',curve),('scores',audit)]:
        pd.DataFrame(r).to_csv(out/(name+'.csv'),index=False)
if __name__=='__main__':main()

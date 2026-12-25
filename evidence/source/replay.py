"""Sensitivity to artificial order. Replications reuse the same records."""
from evaluate import thresholds,rank_cut,select,cal,avg
import numpy as np,pandas as pd
def main():
    T,K=20,4
    with np.load('private/eval.npz') as data:
        z,y,p,m0,m1,dr=[data[k] for k in ['z','y','p','m0','m1','dr']]
    rng=np.random.default_rng(81507);jitter=rng.uniform(-1e-12,1e-12,len(z))
    p=np.clip(p,.02,.98)
    psi=(m1-m0+z*(y-m1)/p-(1-z)*(y-m0)/(1-p))[cal:]
    tuned=pd.read_csv('results/tuned.csv')
    cut={};x={}
    for k,s in [('dr',dr),('risk',m1)]:
        grid=np.sort((s+jitter)[:cal]);x[k]=(s+jitter)[cal:]
        base=rank_cut(grid,T,K,False)
        cut[k]=[thresholds(grid,T,K)[0],base,rank_cut(grid,T,K,True)]
        for obj in ['score','aipw']:
            c=tuned.query("horizon==20 and slots==4 and score==@k and objective==@obj").cut.item()
            cut[k].append(np.where(np.isfinite(base),c,base))
    N=(len(psi)//T)*T
    r=[]
    for seed in range(21):
        idx=np.arange(N) if seed==0 else np.random.default_rng(91770+seed).permutation(N)
        w=psi[idx].reshape(-1,T)
        entry=dict(order=seed)
        for k in x:
            m=x[k][idx].reshape(-1,T)
            for name,c in zip(['dp','fixed','pace','tuned','aipw'],cut[k]):
                alloc=select(m,c,K)
                entry[k+'_'+name]=1e5*np.mean(alloc*w)
            for label in ['tuned','aipw']:
                entry[k+'_vs_'+label]=entry[k+'_dp']-entry[k+'_'+label]
            entry[k+'_gain']=entry[k+'_dp']-entry[k+'_fixed']
        entry['risk_vs_dr']=entry['risk_dp']-entry['dr_dp']
        r.append(entry)
        print(seed,entry['dr_gain'],entry['risk_vs_dr'],flush=True)
    pd.DataFrame(r).to_csv('results/orders.csv',index=False)
if __name__=='__main__':main()

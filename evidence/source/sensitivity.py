from scipy.stats import norm
"""Sensitivity to hypothetical sampling of labels, holding the release feature distribution fixed."""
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
    masks={}
    for k in x:
        for i,name in enumerate(['dp','fixed','pace','tuned']):
            masks[k+'_'+name]=select(x[k][:N].reshape(-1,T),cut[k][i],K)
    def transformed(m,correction,r):
        den=m+r*(1-m)
        return m/den+(r/den**2)*correction
    d=[]
    for r1,r0 in [(1,1),(2,2),(5,5),(2,1),(1,2),(4,2),(2,4)]:
        u=transformed(m1,z*(y-m1)/p,r1)
        v=transformed(m0,(1-z)*(y-m0)/(1-p),r0)
        psi=(u-v)[cal:cal+N].reshape(-1,T)
        for pol,comp in [('dr_dp','dr_fixed'),('dr_dp','dr_tuned'),('risk_dp','risk_tuned'),('risk_dp','dr_dp')]:
            D=masks[pol].astype(float)-masks[comp]
            val=avg(1.e5*(D*psi).mean(1))
            d.append(dict(eligible_ratio=r1,control_ratio=r0,policy=pol,comparator=comp,**val))
    a=pd.DataFrame(d)
    assert np.isclose(a['mean'][1],tuned['mean'][0])
    a.to_csv('results/selection.csv',index=False)
    print(a.pivot(index=['eligible_ratio','control_ratio'],columns=['policy','comparator'],values='mean').round(3))
    b=tuned.copy()
    b['p']=2*norm.sf(abs(b['mean']/b.se))
    ix=np.argsort(b.p.to_numpy())
    b['holm']=0.
    b.loc[b.index[ix],'holm']=np.minimum(1,np.maximum.accumulate(b.p.to_numpy()[ix]*np.arange(len(b),0,-1)))
    b.to_csv('results/family.csv',index=False)
    print(b[b.holm<.05].to_string(index=False))
if __name__=='__main__':main()

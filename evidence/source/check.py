"""Audit the bundled aggregates without any raw observations."""
from pathlib import Path
import numpy as np,pandas as pd
from evaluate import bench
from tune import optimize
from itertools import product
from scipy.stats import norm
def check():
    bench()
    # Enumerate small iid blocks with a proxy reward distinct from the sorting score.
    u=np.array([.15,.85,-.37,.1])
    for T,K in [(4,1),(4,2),(4,3)]:
        draws=np.array(list(product(range(len(u)),repeat=T)))
        val=[]
        for cutoff in range(1,len(u)):
            slots=np.full(len(draws),K)
            U=np.zeros(len(draws))
            for j in range(T):
                take=((draws[:,j]<cutoff)&(slots>0))|(slots==T-j)
                slots-=take
                U+=take*u[draws[:,j]]
            assert np.all(slots==0)
            val.append(U.mean()*1e5/T)
        i,best=optimize(T,K,u)
        assert np.isclose(best,max(val)) and np.isclose(best,val[i-1])
    def tab(name):
        return pd.read_csv(Path('results')/(name+'.csv'))
    counts=tab('counts')
    assert counts.query("sample=='full'").n.sum()==13979592
    assert counts.query("sample=='evaluation'").n.sum()==5979592
    g=tab('family')
    assert len(g)==36 and (g.holm<.05).sum()==1
    assert g.loc[g.holm<.05,'mean'].item()<0
    assert np.allclose(g.dp-g.fixed,g['mean'])
    assert np.allclose(g.hi-g['mean'],norm.ppf(.975)*g.se)
    pairs=tab('contrasts')
    pri=pairs.query("horizon==20 and slots==4 and estimator=='aipw' and policy=='dr_dp' and comparator=='dr_fixed'").iloc[0]
    alt=g.query("score=='dr' and objective=='score' and horizon==20 and slots==4").iloc[0]
    assert np.allclose([pri['mean'],alt['mean'],alt.lo,alt.hi],[8.21781,.68259,-2.00874,3.37391],atol=1.e-5)
    assert round(100*(1-alt['mean']/pri['mean']))==92
    o=tab('orders')
    assert len(o)==21 and np.isclose(o.dr_vs_tuned.iloc[0],alt['mean'])
    assert np.isclose(tab('selection').iloc[1]['mean'],alt['mean'])
    j=tab('rival')
    assert np.allclose(300*j.delta,j.difference) and (j.holm>.05).all()
    assert j.change_sign.sum()==4 and np.isclose(abs(j.difference).median(),6.255)
    a=tab('saturation')
    assert len(a)==32 and np.allclose(a.spill+a.alpha*a.pilot,a.total,atol=1.e-12)
    assert max(a.residual)<1.e-10
    for rule in ['first','second']:
        v=a[(a.rule==rule)&(a.M==48)]
        shortfall=1-v.total.iloc[-1]/v.pilot.iloc[0]
        print(rule,'rollout shortfall vs marginal pilot',round(100*shortfall,2),'%')
    print('Checks passed for the recursions, estimates, figures and adoption identities.')
if __name__=='__main__':check()

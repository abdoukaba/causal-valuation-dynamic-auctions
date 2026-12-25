"""Partial uptake of private regime disclosure. No field estimates are inputs."""
import numpy as np, csv
from pathlib import Path
from experiment import Model
from concurrent.futures import ProcessPoolExecutor
def build(params):
    rule,M,P=params
    hidden=Model(mechanism=rule,M=M,P=P)
    known=Model(mechanism=rule,disclose=True,M=M,P=P)
    mix=Model(mechanism=rule,M=M,P=P)
    baseline=None
    rows=[]
    for a in [0,.10,.25,.5,.7,.75,.9,1.]:
        mix.initial=(1-a)*hidden.initial+a*known.initial
        q,pi,ker,val=mix.solve(tol=1.e-10)
        cohorts=[g.forward(ker,pi) for g in (hidden,known)]
        q0,q1=cohorts[0][0],cohorts[1][0]
        u,v=[k[1]['profit'] for k in cohorts]
        assert np.allclose((1-a)*q0+a*q1,q,atol=2e-10,rtol=0.)
        direct=v-u
        if a==0: baseline=u
        pop=(1-a)*u+a*v
        total=pop-baseline
        spill=u-baseline
        assert abs(val['profit']-pop)<1e-12
        assert abs(spill+a*direct-total)<1.e-12
        seller=2*val['spend']/(M*mix.arr)
        rows.append(dict(rule=rule,M=M,P=P,alpha=a,hidden=u,informed=v,pilot=direct,spill=spill,
                         population=pop,total=total,revenue_per_auction=seller,residual=val['residual']))
        print(rule,M,a,round(direct,8),round(spill,8),round(total,8),flush=True)
    return rows
if __name__=='__main__':
    dest=Path('results');dest.mkdir(exist_ok=True)
    tasks=[(r,t,p) for t,p in [(24,41),(48,81)] for r in ['first','second']]
    with ProcessPoolExecutor(4) as pool:
        rows=sum(list(pool.map(build,tasks)),[])
    with (dest/'saturation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

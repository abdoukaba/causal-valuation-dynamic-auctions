"""Additional projection, information, regularization and Poisson comparisons.
The fixed anchor and all design constants are set here, with no training step.
"""
import numpy as np
from experiment import Model,RES
import csv,json
def save(name,rows):
    with (RES/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

def selection(model,q):
    # At t=0 fix the focal bid and integrate over the equilibrium type-bid law of the rival.
    # Given the own prior = .5. U is the full rival profile, not just its raw bid.
    D=.12+.13*np.arange(2)[:,None,None]+.35*model.bids[None,None,:]
    rows=[]
    for a in range(1,model.A+1):
        win=1-model.mark[:,a,:,:,0]
        dbar=np.sum(q*D,(1,2))
        wbar=np.sum(q*win,(1,2))
        prob=wbar.mean()
        win_value=np.sum(q*win*D)/2/prob
        base=dbar.mean()
        within=(np.sum(q*win*D,(1,2))-wbar*dbar).mean()/prob
        between=.25*np.diff(dbar)[0]*np.diff(wbar)[0]/prob
        assert np.isclose(win_value-base,within+between,atol=2e-14)
        rows.append(dict(mechanism=model.mechanism,bid=model.bids[a],win_probability=prob,
                         unconditional_value=base,winner_value=win_value,within=within,
                         between=between,total=win_value-base))
    return rows

def poisson(model,q,pi,kernels,n=500000,seed=412071):
    """i.i.d. representative-agent policy evaluation.

    The conjectured opponent flow, posterior likelihoods and interpolated policy
    are frozen at the projected fixed point in each time cell. Each trajectory
    receives a genuine rate-H Poisson number of auctions in the unit horizon;
    conditional arrival times are sorted independent uniforms. No other signal
    is present. This yields a comparison with the same timing and interpolation
    as the finite-market simulator but with independent opponents.
    """
    assert not model.disclose
    rng=np.random.default_rng(seed)
    s=rng.integers(0,2,n); b=np.full(n,model.B,dtype=int); p=np.full(n,.5)
    profit=np.zeros(n); spend=np.zeros(n); wins=np.zeros(n)
    ell=np.stack([k[0] for k in kernels]); pol=np.stack(pi)
    counts=rng.poisson(model.H,n)
    # Independent random times per campaign. 'model.M' fills unused slots.
    arrivals=np.full((n,counts.max()),model.M,dtype=np.int16)
    for j in range(counts.max()):
        hit=counts>j
        arrivals[hit,j]=rng.integers(0,model.M,hit.sum())
    arrivals.sort(axis=1)
    cdf=np.cumsum(q.reshape(model.M,-1),axis=1);cdf[:,-1]=1.
    for j in range(counts.max()):
        ids=np.flatnonzero(counts>j)
        t=arrivals[ids,j]
        ract=(cdf[t]<rng.random((len(ids),1))).sum(axis=1)
        rs=ract//(model.A+1);m=ract%(model.A+1)
        z=p[ids]*(model.P-1); lo=np.floor(z).astype(int); hi=np.minimum(model.P-1,lo+1)
        probs=(1-z+lo)[:,None]*pol[t,b[ids],lo]+(z-lo)[:,None]*pol[t,b[ids],hi]
        assert np.allclose(probs.sum(1),1)
        a=(np.cumsum(probs,axis=1)<rng.random((len(ids),1))).sum(1).clip(0,model.A)
        assert np.all(a<=b[ids])
        score=a+model.score_shift[s[ids]]; rival=m+model.score_shift[rs]
        win=(a>0)&((m==0)|(score>rival)|((score==rival)&(rng.random(len(ids))<.5)))
        price=a if model.mechanism=='first' else np.where(m==0,0,np.maximum(0,rival-model.score_shift[s[ids]]))
        cost=np.where(win,price,0)
        mark=np.where(win,cost+1,0)
        assert np.all((cost>=0)&(cost<=a))
        b[ids]-=cost
        profit[ids]+=win*(.12+.13*s[ids]+.35*model.bids[m])-model.h*cost
        spend[ids]+=model.h*cost; wins[ids]+=win
        l0=ell[t,0,a,mark];l1=ell[t,1,a,mark]
        den=(1-p[ids])*l0+p[ids]*l1
        assert np.all(den>0)
        p[ids]=p[ids]*l1/den
    assert np.allclose(b*model.h+spend,.4)
    d=dict(mechanism=model.mechanism,n=n,seed=seed)
    for key,vals in [('profit',profit),('spend',spend),('wins',wins),('posterior_variance',(p-.5)**2),('auctions',counts)]:
        d[key]=np.mean(vals);d[key+'_se']=np.std(vals,ddof=1)/np.sqrt(n)
    return d

def main():
    rows=[]; sel=[]; po=[];refine=[]
    for idx,mech in enumerate(['first','second']):
        for reg in ['uniform','anchor','shannon']:
            m=Model(mechanism=mech,regularizer=reg)
            q,pi,ks,s=m.solve()
            kl=s.get('kl',-s.get('entropy',0))
            rows.append(dict(mechanism=mech,regularizer=reg,profit=s['profit'],spend=s['spend'],
                             monetary_br=s['monetary_br'],gap=s['gap'],relative_profit=s['profit']/s['monetary_br'],
                             regularized_objective=s['profit']-m.eps*kl,
                             expected_kl_or_negative_shannon=kl,residual=s['residual'],budget_identity=s['budget_identity']))
            print('reg',rows[-1],flush=True)
            if reg=='uniform':
                sel.extend(selection(m,q[0]))
                po.append(poisson(m,q,pi,ks,seed=412071+idx))
                print('fresh',po[-1],flush=True)
                refine.append(dict(mechanism=mech,positive_bids=m.A,budget_levels=m.B+1,belief_nodes=m.P,time_cells=m.M,**s))
        save('regularizers.csv',rows)
        save('selection.csv',sel)
        save('poisson.csv',po)
        # One dimension at a time: ticks, time cells or posterior nodes.
        for A,P,M in [(4,41,24),(16,41,24),(8,41,12),(8,41,48),(8,41,96),(8,21,24),(8,81,24)]:
            m=Model(A,P,M,mechanism=mech)
            _,_,_,s=m.solve()
            refine.append(dict(mechanism=mech,positive_bids=A,budget_levels=2*A+1,belief_nodes=P,time_cells=M,**s))
            print('refine',refine[-1],flush=True)
            save('refinement.csv',refine)
    # The 33-bid supplement to the tick path is already run by extra_experiments.py.
    refine.extend(json.loads((RES/'bid_refinement.json').read_text()))
    save('refinement.csv',refine)
if __name__=='__main__':main()

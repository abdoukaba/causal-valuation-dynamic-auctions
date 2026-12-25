"""Continuous-time outer intervals at H=1 for the conditional transfer exercise.
Run from replication/ after empirical_transport.py. All probability bounds are
directed integers. These are bounds over the imposed value box, not statistical
coverage statements about the data-generating markets.
"""
import json
from pathlib import Path
import numpy as np
from verify_tiles import Proof, S, mn, mx, san, up
root=Path(__file__).resolve().parent
class FixedBackground(Proof):
    def __init__(self,rule,counts):
        super().__init__(rule,'G0',120,120,900,1000,24,10140,1000,False)
        self.counts=np.zeros(9,dtype=np.int64)
        self.counts[[1,4,7,8]]=counts
        self.nobs=int(self.counts.sum())
        assert self.nobs==2060266 and (self.counts>=0).all()
        # Tighten the two centered intercept intervals by outward rounding:
        # point estimates lie within [0.120730,.120731],[.250722,.250723].
        win=self.wins*5
        base=self.gl+10140*win
        delta=np.array([730,722])[:,None,None,None]
        self.gl=base+win*(delta-9400)
        self.gh=base+win*(delta+1+9400)
    def lo(self,c):
        # Conditional distribution of rival bid given type: 90% endogenous,
        # 10% fixed. Use floor division before averaging across the two types.
        assert np.abs(c).max()<25*S
        bg=(c@self.counts)//self.nobs
        return (9*mn(c,self.ql,self.qu)+bg).sum(-1)//20

def compute(rule,counts):
    p=FixedBackground(rule,counts)
    p.trap(12)
    l,u=p.box
    # Interval and occupancy for this final invariant box, retaining the
    # different bounds at different times for profits and average bids.
    p.interval(l,u)
    p.occupancy()
    pl,ph,plh,phh=map(np.array,zip(*p.polbox))
    def cap(x,y):
        best=np.maximum.accumulate(x[:,::-1],axis=1)[:,::-1]
        return up(p.occ@best+p.fresh[:,None,None]*np.minimum(0,y-best[:,-1])[:,None],S)
    low=np.maximum(l,-cap(-pl,-plh)); high=np.minimum(u,cap(ph,phh))
    san(low,high)
    bids=np.arange(9)*250000
    floor=mn(bids,low,high)
    ceil=mx(bids,low,high)
    # The rival conditional law is in the same time-specific enclosure as
    # the focal law. Relax equality while taking the two simplex extrema.
    profit_l=[];profit_u=[]
    for ll,hh in zip(low,high):
        p.ql,p.qu=ll,hh
        profit_l.append(mn(p.lo(p.gl),ll,hh))
        profit_u.append(mx(p.hi(p.gh),ll,hh))
    profit_l=np.array(profit_l); profit_u=np.array(profit_u)
    def bounds(lo,hi):
        assert np.all(lo<=hi)
        return [int(lo.sum())//lo.size,int(up(hi.sum(),hi.size))]
    return dict(bid=bounds(floor,ceil),profit=bounds(profit_l,profit_u),
                lower=low.tolist(),upper=high.tolist())
def main():
    a=json.loads((root/'results/transport_summary.json').read_text())
    assert all(x<=1e6*v<=x+1 for x,v in zip([120730,250722],a['intercepts']))
    d=json.loads((root/'transport_inputs/thresholds.json').read_text())
    results=dict(scale=S)
    for rule in ['first','second']:
        for bg in ['paid','low_rival']:
            c=np.array(d['winning_payments_below'])
            if bg=='low_rival':c+=d['binding_at_or_above']
            counts=np.diff(np.r_[0,c,d['wins'],d['n']])
            assert np.allclose(counts/d['n'],a['background'][bg])
            rec=compute(rule,counts)
            print(rule,bg,rec['bid'],rec['profit'],flush=True)
            results[rule+'_'+bg]=rec
    (root/'results/transport_bounds.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()

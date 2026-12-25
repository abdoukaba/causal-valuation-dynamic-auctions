"""Standard-library audit of published quantities and independent flow-box LPs.
This checks the recorded conditional enclosures, not the control recursions
that produced them. Rebuild the latter with transport_bounds.py.
"""
from pathlib import Path
from fractions import Fraction as F
import csv, json
from statistics import mean, stdev
from math import sqrt
base=Path(__file__).resolve().parent
results=base/'results'
def rows(name):
    with (results/name).open() as f:return list(csv.DictReader(f))

def extreme(c,bounds,maximum):
    # Optimizer over an interval simplex by greedy assignment in objective order.
    low,high=bounds
    assert len(c)==len(low)==len(high)==9
    assert all(0<=l<=h<=1 for l,h in zip(low,high)) and sum(low)<=1<=sum(high)
    x=list(low); free=1-sum(low)
    for i in sorted(range(len(c)),key=c.__getitem__,reverse=maximum):
        take=min(free,high[i]-low[i]);free-=take;x[i]+=take
    assert free==0
    return sum(a*b for a,b in zip(c,x))

def exposures():
    obj=json.loads((results/'transport_bounds.json').read_text())
    scale=obj['scale'];assert scale==10**7
    d=json.loads((base/'transport_inputs/thresholds.json').read_text())
    for rule in ['first','second']:
        for bg in ['paid','low_rival']:
            rec=obj[rule+'_'+bg]
            p,q=[a+(bg=='low_rival')*b for a,b in zip(d['winning_payments_below'],d['binding_at_or_above'])]
            b=[F(0)]*9
            b[1],b[4],b[7],b[8]=[F(x,d['n']) for x in [p,q-p,d['wins']-q,d['n']-d['wins']]]
            bids=[F(i,40) for i in range(9)]
            assert len(rec['lower'])==len(rec['upper'])==24
            for upper in (False,True):
                mb=profit=F(0)
                offset=[F('.130131'),F('.260123')] if upper else [F('.111330'),F('.241322')]
                for l,h in zip(rec['lower'],rec['upper']):
                    bound=[[[F(v,scale) for v in node[s]] for node in [l,h]] for s in (0,1)]
                    for s in (0,1):
                        mb+=extreme(bids,bound[s],upper)/48
                        values=[]
                        for a in range(9):
                            val=F(0)
                            for r in (0,1):
                                payoffs=[]
                                for m in range(9):
                                    dif=a+4*s-m-4*r
                                    win=0 if a==0 else (1 if m==0 or dif>0 else (F(1,2) if dif==0 else 0))
                                    payment=bids[a] if rule=='first' else (F(max(0,m+4*(r-s)),40) if m else F(0))
                                    payoffs.append(win*(offset[s]+F('.35')*bids[m]-payment))
                                val+=(9*extreme(payoffs,bound[r],upper)+sum(x*y for x,y in zip(payoffs,b)))/20
                            values.append(val)
                        profit+=extreme(values,bound[s],upper)/48
                for field,v in [('bid',mb),('profit',profit)]:
                    a=F(rec[field][int(upper)],scale)
                    assert 0<=(a-v if upper else v-a)<F(1,10**5)
    floor=min(obj['second_'+p]['profit'][0] for p in ['paid','low_rival'])
    ceil=max(obj['first_'+p]['profit'][1] for p in ['paid','low_rival'])
    assert F(floor-ceil,scale)>=F('.01122')
    print('All conditional bid and profit bounds pass. Minimum cross-proxy gap:',float(F(floor-ceil,scale)))
def check():
    raw=rows('causal_market_blocks.csv');fin=rows('causal_market.csv')
    assert len(raw)==4096 and len(fin)==8
    for r in fin:
        block=[v for v in raw if (v['rule'],v['N'])==(r['rule'],r['N'])]
        assert len(block)==512 and sum(int(v['markets']) for v in block)==4194304
        for key in ('ipw_first','true_first','interference','attributed','ipw_second'):
            x=[float(v[key]) for v in block]
            assert abs(float(r[key])-mean(x))<1e-14
            assert abs(float(r[key+'_se'])-stdev(x)/sqrt(len(x)))<1e-14
        for k in ('first','sequence'):
            assert abs(float(r[k+'_error'])/float(r[k+'_error_se']))<1.89
    print('33,554,432 markets in 4,096 independent blocks checked.')
    for r in rows('causal_disclosure.csv'):
        p,t,a=[float(r['profit_'+k]) for k in ['hidden','tagged','all']]
        assert p<a<t and abs(float(r['profit_feedback'])-(a-t))<1e-13
        print(r['mechanism'],r['time_cells'],'offset percentage',round(100*(t-a)/(t-p),2))
    exposures()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    check()

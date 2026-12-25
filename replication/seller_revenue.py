"""Reproduce the seller payments in the main monetary table, including no-sales.

Run beside experiment.py after experiment.py and certificate_examples.py.
The independent pair sum prices both settlement rules on a common distribution
of profiles. This is a one-decision accounting comparison without reoptimization.
"""
import csv
from math import expm1
from pathlib import Path
import numpy as np
from experiment import Model

RES=Path(__file__).resolve().parent/'results'

def pair_payments(q):
    # Average across equally likely time cells, independently sampling each
    # participant's regime and action jointly from that cell's conjecture.
    n=q.shape[2]-1
    assert n%2==0 and q.shape[1]==2
    tick=.20/n
    codes=[(s,i) for s in range(2) for i in range(n+1)]
    r_f=r_c=gross=0.
    for s,i in codes:
        if i==0: continue
        for r,j in codes:
            lead=i+s*(n//2)-j-r*(n//2)
            win=1. if j==0 or lead>0 else (.5 if lead==0 else 0.)
            if win==0.: continue
            c=max(0,j+(r-s)*(n//2)) if j else 0
            assert 0<=c<=i
            mass=2*win*np.mean(q[:,s,i]*q[:,r,j])  # either participant can win
            r_f+=mass*i*tick
            r_c+=mass*c*tick
            gross+=mass*(.12+.13*s+.35*j*tick)
    return r_f,r_c,gross

def main():
    rows=[]
    for src in ('certificate_examples','equilibrium'):
        with (RES/(src+'.csv')).open() as f:
            for a in csv.DictReader(f):
                if a.get('regularizer','uniform')!='uniform':continue
                if tuple(int(a[k]) for k in ('positive_bids','belief_nodes','time_cells'))!=(8,41,24):continue
                mechanism=a['mechanism'].split('-')[0]
                disclose=a['mechanism'].endswith('-disclosed')
                H=float(a['H']);eps=float(a['epsilon']);M=int(a['time_cells'])
                arrivals=-M*expm1(-H/M)
                _,_,_,st=Model(H=H,eps=eps,mechanism=mechanism,disclose=disclose).solve()
                for key in ('profit','spend','monetary_br','gap'):
                    assert abs(st[key]-float(a[key]))<1e-10
                q,_,_,_=Model(H=H,eps=eps,mechanism=mechanism,disclose=disclose).solve(tol=1.e-11)
                r_f,r_c,gross=pair_payments(q)
                profit=float(a['profit']); spend=float(a['spend']);value=profit+spend
                receipts=2*spend/arrivals
                err=abs((r_f if mechanism=='first' else r_c)-receipts)
                assert err<2e-8 and abs(2*value/arrivals-gross)<2e-8
                row=dict(H=H,epsilon=eps,mechanism=mechanism,entry='Disclosed' if disclose else 'Hidden',
                         retained_arrivals=arrivals,gross_value=value,spend=spend,profit=profit,
                         monetary_br=float(a['monetary_br']),gap=float(a['gap']),
                         seller_per_auction=receipts,pair_first=r_f,pair_critical=r_c,
                         gross_per_auction=gross,own_rule_check_error=err)
                rows.append(row)
    assert len(rows)==8
    with (RES/'seller_revenue.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for r in rows:
        print(f"{r['H']:.2f} & {r['epsilon']:.2f} & {('First' if r['mechanism']=='first' else 'Critical')} & {r['entry']} & "+
              ' & '.join(f'{r[k]:.6f}' for k in ('gross_value','spend','profit','monetary_br','gap','seller_per_auction'))+' \\\\')
    print('Largest absolute discrepancy in revenue per auction',max(r['own_rule_check_error'] for r in rows))
    first,critical=[r for r in rows if r['entry']=='Hidden' and r['H']==1 and r['epsilon']==.12]
    for k in ('gross_value','spend','profit','seller_per_auction'):
        print(k,critical[k]-first[k],100*(critical[k]/first[k]-1))
    print('Reprice first-price profiles at critical prices, then re-equilibrate',
          first['pair_first'],first['pair_critical'],critical['pair_critical'])
    print('Savings share of advertiser profit gain',(first['spend']-critical['spend'])/(critical['profit']-first['profit']))
if __name__=='__main__':main()

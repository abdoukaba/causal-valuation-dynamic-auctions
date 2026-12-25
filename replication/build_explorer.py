"""Run beside experiment.py and explorer_template.html. Writes the offline explorer."""
import base64
import csv
import json
from pathlib import Path
import numpy as np
from experiment import Model,RES

HERE=Path(__file__).resolve().parent
def packed(x):
    return base64.b64encode(np.ascontiguousarray(x,dtype='<f8').tobytes()).decode('ascii')

def payload():
    records=[]
    for f in ('equilibrium.csv','certificate_examples.csv'):
        with (RES/f).open() as fp:
            records.extend(csv.DictReader(fp))
    with (RES/'anchor_performance.csv').open() as fp:
        anchors=list(csv.DictReader(fp))
    data={}
    for h,e,id_ in [(1.,.12,'base'),(1.,.12,'anchor'),(.15,.12,'brief'),(1.,.65,'high')]:
        for rule in ('first','second'):
            model=Model(A=8,P=41,M=24,H=h,eps=e,mechanism=rule,regularizer='anchor' if id_=='anchor' else 'uniform')
            q,pi,k,s=model.solve()
            _,values=model.backward(k)
            reference=next(x for x in records if x['mechanism']==rule and float(x['H'])==h
                           and float(x['epsilon'])==e and int(x['positive_bids'])==8
                           and x.get('regularizer','uniform')=='uniform')
            if id_=='anchor':
                reference=next(x for x in anchors if x['mechanism']==rule and float(x['epsilon'])==e
                               and x['reference']=='original')
            for field in ('profit','spend','monetary_br','gap','residual'):
                assert abs(float(reference[field])-s[field])<1e-10
            # 24 next-cell value tables, 17 budgets, 41 belief nodes.
            # Mark likelihoods and current expected reward conditional on the regime.
            # No random values or coarse rounding are introduced in the explorer.
            key=id_+'_'+rule
            datum=dict(h=h,eps=e,anchor=id_=='anchor',V=packed(np.stack(values[1:])),L=np.stack([x[0] for x in k]).tolist(),
                       R=np.stack([x[1][[0,-1]] for x in k]).tolist(),s=s)
            data[key]=datum
            print(key,s['profit'],s['residual'],flush=True)
    return data

def contrasts():
    """Pilot and rollout contrasts from refine_offsets.py, in units of 1e-3 per campaign."""
    def rows(name):
        with (RES/name).open() as fp:
            return list(csv.DictReader(fp))
    def pack(r):
        return dict(pp=1e3*float(r['profit_pilot']),pr=1e3*float(r['profit_rollout']),off=float(r['offset']),
                    sp=1e3*float(r['spend_pilot']),sr=1e3*float(r['spend_rollout']))
    out=[]
    ref=rows('grid_refinement.csv')
    for (M,P),label in [(('24','41'),'Benchmark, grid (24, 41)'),(('192','321'),'Benchmark, finest grid (192, 321)')]:
        sel={r['rule']:pack(r) for r in ref if (r['M'],r['P'])==(M,P)}
        out.append(dict(label=label,first=sel['first'],second=sel['second']))
    names={('eps','0.06'):'Temperature ε = 0.06',('eps','0.08'):'Temperature ε = 0.08',('eps','0.16'):'Temperature ε = 0.16',
           ('eps','0.24'):'Temperature ε = 0.24',('eps','0.36'):'Temperature ε = 0.36',('regularizer','anchor'):'Gaussian reference',
           ('regularizer','shannon'):'Shannon entropy penalty',('b0','12'):'Budget 0.30',('b0','8'):'Budget 0.20',('b0','4'):'Budget 0.10',
           ('H','0.5'):'Horizon H = 0.5',('H','2.0'):'Horizon H = 2',('atom','0.1111111111111111'):'17 bids, abstention weight 1/9',('A','16'):'17 bids, uniform reference'}
    groups={}
    for r in rows('robustness.csv'):
        key=next(k for k in [('atom',r['atom']),('A',r['A']),('eps',r['eps']),('regularizer',r['regularizer']),('b0',r['b0']),('H',r['H'])] if k[1])
        groups.setdefault(names[key],{})[r['rule']]=pack(r)
    for label in names.values():
        out.append(dict(label=label,first=groups[label]['first'],second=groups[label]['second']))
    return out

if __name__=='__main__':
    data=payload()
    source=(HERE/'explorer_template.html').read_text(encoding='utf-8')
    assert source.count('PAYLOAD_HERE')==1 and source.count('CONTRASTS_HERE')==1
    source=source.replace('CONTRASTS_HERE',json.dumps(contrasts(),separators=(',',':'),allow_nan=False))
    (HERE/'Gibbs_Auction_Explorer.html').write_text(source.replace('PAYLOAD_HERE',json.dumps(data,separators=(',',':'),allow_nan=False)),encoding='utf-8')

"""Recompute all final quadratic comparisons independently with Decimal."""
import json
from pathlib import Path
from decimal import Decimal as D, getcontext
getcontext().prec=60
doc=json.loads((Path(__file__).parent/'results'/'tight_budget_certificate.json').read_text())
scale=D(doc['scale'])
assert len(doc['certificates'])==6
for rec in doc['certificates']:
    assert rec['initial_budget_ticks']==8 and rec['H_min']==990 and not rec['any_signal']
    assert len(rec['lower_bid'])==len(rec['upper_bid'])==rec['slabs']
    for lo,hi in zip(rec['lower_bid'],rec['upper_bid']):
        assert len(lo)==len(hi)==2
        for l,h in zip(lo,hi):
            assert len(l)==len(h)==9 and all(0<a<=b<=scale for a,b in zip(l,h))
            assert sum(l)<=scale<=sum(h)
    rows=[[D(v)/scale for v in row] for row in rec['slab_data']]
    n=rec['slabs']
    assert len(rows)==n and all(len(r)==8 and min(r)>=0 and r[5]>0 for r in rows)
    dt=D(rec['H_max'])/D(doc['parameter_scale'])/D(n)
    t=[chi*w*w for d,j,v,b,chi,w,z,r in rows]
    exposure=[v*w for d,j,v,b,chi,w,z,r in rows]
    z2=[]
    for i,(_,j,v,b,chi,w,z,r) in enumerate(rows):
        value=j*w+b*(dt*sum(t[:i+1])).sqrt()+dt*sum(exposure[i:])
        assert value<=z
        z2.append(value*value)
        ratio=(z2[-1]+dt*(sum(z2)+sum(t[:i+1]))).sqrt()/w
        assert ratio<=r<1
    assert max(r[-1] for r in rec['slab_data'])==rec['upper']<int(scale)
    print(rec['reference'],rec['case'],rec['rule'],D(rec['upper'])/scale)
print('All 264 cell comparisons verified with 60-digit decimal arithmetic.')

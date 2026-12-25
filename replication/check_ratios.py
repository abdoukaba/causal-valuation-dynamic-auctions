"""Recompute all final quadratic comparisons independently with Decimal."""
import json
from pathlib import Path
from decimal import Decimal as D, getcontext
getcontext().prec=60
doc=json.loads((Path(__file__).parent/'results'/'sharp_certificate.json').read_text())
scale=D(doc['scale'])
assert len(doc['certificates'])==11
for rec in doc['certificates']:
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

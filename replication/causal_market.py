"""One randomized campaign per independent Poisson market, with shadow policies.
Use python causal_market.py [--summaries-only]. Full run needs a C++17 compiler.
Only the randomized estimates use the logged trajectory. Oracle contrasts and
the isolated, signed second-encounter effect use the known simulation model.
"""
import numpy as np
from pathlib import Path
import tempfile, subprocess, sys, os, io, csv
from experiment import Model,RES
root=Path(__file__).resolve().parent
blocks=512
per_block=8192
sizes=(4,16,64,256)
fields='arrive offered second true_first ipw_first attributed baseline_win interference ipw_second unchanged'.split()
def store(fn,rows):
    with (RES/fn).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys());out.writeheader();out.writerows(rows)

def inputs(path,rule):
    m=Model(mechanism=rule)
    q,pi,kernels,base=m.solve()
    assert base['residual']<2e-8
    pi=np.array(pi)
    assert np.allclose(pi.sum(-1),1) and np.all(pi>=0)
    # Conditional mean monetary reward of .10 against state (r,b,p) at cell t.
    value=np.einsum('tbpa,sra->tsrbp',pi,m.rew[:,4,:,:])
    like=np.stack([k[0] for k in kernels])
    assert np.allclose(like.sum(-1),1)
    with path.open('wb') as f:
        for x in [pi.cumsum(axis=-1),like,value]:
            np.ascontiguousarray(x,dtype=np.float64).tofile(f)
def simulate():
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'tables.bin'; exe=Path(d)/'pairs'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17',
                        str(root/'causal_pairs.cpp'),'-o',str(exe)],check=True)
        for j,rule in enumerate(('first','second')):
            inputs(path,rule)
            for n in sizes:
                seed=1830000+j*1000+n
                data=subprocess.check_output([str(exe),str(path),str(n),str(blocks),
                                         str(per_block),str(j),str(seed)],text=True)
                table=np.loadtxt(io.StringIO(data))
                assert table.shape==(blocks,len(fields))
                for k,v in enumerate(table):
                    rows.append(dict(rule=rule,N=n,seed=seed,block=k,markets=per_block,**dict(zip(fields,v))))
                print(rule,n,table.mean(0),flush=True)
    store('causal_market_blocks.csv',rows)

def audit():
    with (RES/'causal_market_blocks.csv').open() as f:raw=list(csv.DictReader(f))
    assert len(raw)==2*len(sizes)*blocks
    rows=[]
    for j,rule in enumerate(('first','second')):
        for n in sizes:
            group=[r for r in raw if r['rule']==rule and int(r['N'])==n]
            assert [int(r['block']) for r in group]==list(range(blocks))
            assert all(int(r['seed'])==1830000+j*1000+n and int(r['markets'])==per_block for r in group)
            v={k:np.array([float(i[k]) for i in group]) for k in fields}
            assert ((v['second']<=v['arrive']) & (v['unchanged']<=v['second'])).all()
            r=dict(rule=rule,N=n,markets=blocks*per_block)
            def add(name,x):
                r[name]=x.mean(); r[name+'_se']=x.std(ddof=1)/np.sqrt(blocks)
            for k,x in v.items():add(k,x)
            add('true_sequence',v['true_first']+v['interference'])
            add('ipw_sequence',v['ipw_first']+v['ipw_second'])
            add('scaled_interference',(n-1)*v['interference'])
            add('attribution_gap',v['attributed']-v['true_first'])
            for k,x in [('first',v['ipw_first']-v['true_first']),
                        ('later',v['ipw_second']-v['interference']),
                        ('sequence',v['ipw_first']+v['ipw_second']-v['true_first']-v['interference']),
                        ('naive',v['attributed']-v['true_first']-v['baseline_win']),
                        ('offer',v['offered']-.5*v['arrive']),
                        ('arrival',v['arrive']-(1-np.exp(-1))),
                        ('return',v['second']-(1-2*np.exp(-1)))]:
                add(k+'_error',x)
                assert abs(x.mean()) < 6*r[k+'_error_se']
            print(rule,n,' '.join(k+'=%.8g (%.3g)'%(r[k],r[k+'_se']) for k in
                ['true_first','ipw_first','attributed','interference','ipw_sequence']),flush=True)
            rows.append(r)
    store('causal_market.csv',rows)
if __name__=='__main__':
    if '--summaries-only' not in sys.argv:simulate()
    audit()

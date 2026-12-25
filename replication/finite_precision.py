"""Higher-precision finite-market check for Figure 4(b) and supplementary Table 7.

Requires experiment.py and comparisons.py. Recreates the market-level outcomes,
the independent-campaign blocks, their summaries and the figure. The original
pilot files are left in place for transparent side-by-side comparison.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import norm
from experiment import Model,RES
from comparisons import save,poisson

R = 4096
SIZES = [128,512,2048]
BLOCKS, PER_BLOCK = 32, 256000
Z6 = norm.ppf(1-0.05/(2*6))
KEYS = ['profit','spend','wins','posterior_variance']

def matched(m,pi,kernels,N,seed):
    """Simulate simultaneous pairs, iterating events in order across worlds.

    Each row is a separate market. Given count C~Poisson(N H/2) for that
    market, sort C iid uniform cell indices. Conditional on the indices, draw
    distinct pairs with replacement across events. Each row has its own states.
    """
    assert not m.disclose and m.H==1 and m.A==8
    rng=np.random.default_rng(seed)
    s=rng.integers(0,2,(R,N),dtype=np.int8)
    b=np.full((R,N),m.B,dtype=np.int16)
    p=np.full((R,N),.5)
    C=rng.poisson(N*m.H/2,R)
    arrivals=np.full((R,C.max()),m.M,dtype=np.int16)
    arrivals[np.arange(C.max())[None,:] < C[:,None]]=rng.integers(0,m.M,C.sum(),dtype=np.int16)
    arrivals.sort(axis=1)
    totals=np.zeros((R,3))
    cdf=np.cumsum(np.stack(pi),axis=-1)
    cdf=np.where(np.arange(m.A+1)[None,None,None,:] >= np.arange(m.B+1)[None,:,None,None],
                 1.,cdf)
    cdf[:,:,:,-1]=1.
    ell=np.stack([k[0] for k in kernels])
    for h in range(C.max()):
        ix=np.flatnonzero(C>h); r=ix[:,None]; ni=len(ix); t=arrivals[ix,h,None]
        i=rng.integers(N,size=ni); j=rng.integers(N-1,size=ni); j+=j>=i
        pair=np.column_stack([i,j]); assert np.all(pair[:,0]!=pair[:,1])
        typ=s[r,pair]; bal=b[r,pair]; pr=p[r,pair]
        z=pr*(m.P-1); lo=np.floor(z).astype(int); hi=np.minimum(lo+1,m.P-1)
        w=(z-lo)[:,:,None]
        thresholds=(1-w)*cdf[t,bal,lo]+w*cdf[t,bal,hi]
        act=(thresholds<rng.random((ni,2,1))).sum(-1)
        assert np.all((act<=bal)&(act<=m.A))
        shift=m.score_shift[typ]; score=np.where(act>0,act+shift,-1)
        u=rng.random(ni)
        choose=(score[:,1]>score[:,0])|((score[:,1]==score[:,0])&(u<.5))
        win=(act>0)&(np.arange(2)[None,:]==choose[:,None])
        assert np.all(win.sum(1)==(act>0).any(1))
        cost=win*(act if m.mechanism=='first' else np.maximum(0,score[:,::-1]-shift))
        assert np.all((cost>=0)&(cost<=act))
        mark=win.astype(int)+cost
        b[r,pair]=bal-cost
        l0=ell[t,0,act,mark]; l1=ell[t,1,act,mark]
        den=pr*l1+(1-pr)*l0
        assert np.all(den>0)
        p[r,pair]=pr*l1/den
        gross=win*(.12+.13*typ+.35*m.bids[act[:,::-1]])
        totals[ix,0]+=(gross-cost*m.h).sum(1)
        totals[ix,1]+=cost.sum(1)*m.h
        totals[ix,2]+=win.sum(1)
    totals/=N
    assert np.all(b>=0) and np.allclose(totals[:,1]+b.mean(1)*m.h,.4)
    assert np.all((p>=0)&(p<=1))
    vals=np.column_stack([totals,((p-.5)**2).mean(1)])
    return [dict(mechanism=m.mechanism,N=N,seed=seed,replication=i+1,
                 **dict(zip(KEYS,vals[i]))) for i in range(R)]

def simulate():
    reps=[]; blocks=[]
    for j,mech in enumerate(['first','second']):
        m=Model(mechanism=mech)
        q,pi,kernels,base=m.solve()
        assert base['residual'] < 2e-8
        print(mech,'projected',base['profit'],flush=True)
        for N in SIZES:
            reps.extend(matched(m,pi,kernels,N,710000+10000*j+N))
            print(mech,N,'completed',flush=True)
        for i in range(BLOCKS):
            blocks.append(poisson(m,q,pi,kernels,n=PER_BLOCK,seed=810000+1000*j+i))
        print(mech,'reference done',flush=True)
    save('matched_precision_raw.csv',reps)
    save('independent_precision_blocks.csv',blocks)
def read(name):
    with (RES/name).open() as f:return list(csv.DictReader(f))

def summarize():
    reps=read('matched_precision_raw.csv')
    blocks=read('independent_precision_blocks.csv')
    assert len(reps)==2*len(SIZES)*R and len(blocks)==2*BLOCKS
    lasts=read('finite.csv'); oldfresh=read('poisson.csv')
    results=[]; ref=[]
    for j,mech in enumerate(['first','second']):
        z=[x for x in blocks if x['mechanism']==mech]
        n=PER_BLOCK*BLOCKS
        assert [int(r['seed']) for r in z]==list(range(810000+1000*j,810000+1000*j+BLOCKS))
        assert all(int(r['n'])==PER_BLOCK for r in z)
        f=dict(mechanism=mech,n=n)
        for key in KEYS+['auctions']:
            means=np.array([float(i[key]) for i in z])
            ses=np.array([float(i[key+'_se']) for i in z])
            f[key]=means.mean()
            ss=(PER_BLOCK-1)*PER_BLOCK*(ses**2).sum()+PER_BLOCK*((means-means.mean())**2).sum()
            f[key+'_se']=np.sqrt(ss/(n-1)/n)
        ref.append(f)
        print(f,flush=True)
        for N in SIZES:
            r=[x for x in reps if x['mechanism']==mech and int(x['N'])==N]
            assert [int(x['replication']) for x in r]==list(range(1,R+1))
            assert all(int(x['seed'])==710000+10000*j+N for x in r)
            data=dict(mechanism=mech,N=N,reps=R)
            for key in KEYS:
                v=np.array([float(x[key]) for x in r])
                data[key]=v.mean()
                data[key+'_se']=v.std(ddof=1)/np.sqrt(R)
            gap=data['profit']-f['profit']
            se=np.hypot(data['profit_se'],f['profit_se'])
            pilot=next(x for x in lasts if x['mechanism']==mech and int(x['N'])==N)
            refpilot=next(x for x in oldfresh if x['mechanism']==mech)
            oldgap=float(pilot['profit'])-float(refpilot['profit'])
            oldse=np.hypot(float(pilot['profit_se']),float(refpilot['profit_se']))
            data.update(gap=gap,se=se,z=gap/se,point_lo=gap-1.96*se,point_hi=gap+1.96*se,
                        bonf_lo=gap-Z6*se,bonf_hi=gap+Z6*se,
                        pilot_gap=oldgap,pilot_se=oldse,pilot_z=oldgap/oldse)
            print(mech,N,'mean %.8f se %.8f gap %.8f se %.8f z %.4f pilot_z %.4f'%(
                data['profit'],data['profit_se'],gap,se,gap/se,oldgap/oldse))
            results.append(data)
    save('matched_precision.csv',results)
    save('independent_precision.csv',ref)

if __name__=='__main__':
    import sys
    if '--summaries-only' not in sys.argv:simulate()
    summarize()

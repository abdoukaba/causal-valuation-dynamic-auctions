"""Fit allocation scores. Input is the original gzip Criteo v2.1 CSV.
Run in a private working directory. Do not redistribute the cache.
"""
import numpy as np, pandas as pd, hashlib, sys, json, os
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier as Classifier, HistGradientBoostingRegressor as Regressor
from threadpoolctl import threadpool_limits

raw=Path(sys.argv[1])
out=Path('results');out.mkdir(exist_ok=True)
cache=Path('private');cache.mkdir(exist_ok=True)
SEED=81243
with raw.open('rb') as f:
    fingerprint=hashlib.file_digest(f,'sha256').hexdigest()
assert fingerprint=='2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc'
N=13979592
n0,n1,n2=4000000,7000000,8000000
a=np.empty((N,16),dtype=np.float32)
j=0
for batch in pd.read_csv(raw,dtype='float32',chunksize=250000):
    a[j:j+len(batch)]=batch.to_numpy()
    j+=len(batch)
assert j==N
assert list(batch.columns)==[f'f{i}' for i in range(12)]+['treatment','conversion','visit','exposure']
assert np.isfinite(a).all() and np.isin(a[:,12:],[0,1]).all()
rng=np.random.default_rng(SEED)
rng.shuffle(a,axis=0)
X=np.ascontiguousarray(a[:,:12]); z,y,v,e=a[:,12:].astype('int8').T.copy()
del a,batch
assert (e[z==0]==0).all()
sums=[]
for sub,l,r in [('nuisance',0,n0),('policy',n0,n1),('calibration',n1,n2),('evaluation',n2,N),('full',0,N)]:
    for arm in [0,1]:
        ids=np.flatnonzero(z[l:r]==arm)+l
        sums.append(dict(sample=sub,arm=arm,n=len(ids),conversions=y[ids].sum(),visits=v[ids].sum(),exposure=e[ids].sum()))
pd.DataFrame(sums).to_csv(out/'counts.csv',index=False)
print('Parsed',N,flush=True)
def score(trainids,outcome,name,start=n0,reg=False):
    kw=dict(max_iter=70,max_leaf_nodes=15,min_samples_leaf=500,learning_rate=.09,l2_regularization=1.,early_stopping=False,random_state=SEED)
    cls=Regressor if reg else Classifier
    m=cls(**kw).fit(X[trainids],outcome)
    f=m.predict if reg else lambda x:m.predict_proba(x)[:,1]
    result=np.concatenate([f(X[j:j+250000]) for j in range(start,len(z),250000)])
    print(name,len(trainids),result.shape,flush=True)
    return result
with threadpool_limits(limits=4):
    u0=np.flatnonzero(z[:n0]==0)
    u1=np.flatnonzero(z[:n0]==1)
    p=score(np.arange(n0),z[:n0],'propensity')
    m0=score(u0,y[u0],'mu0')
    m1=score(u1,y[u1],'mu1')
    pp=np.clip(p,.02,.98)
    delta=m1-m0
    zz,yy=z[n0:],y[n0:]
    psi=delta+zz*(yy-m1)/pp-(1-zz)*(yy-m0)/(1-pp)
    c=score(np.arange(n0,n1),psi[:n1-n0],'dr',n1,True)
    base=n1-n0
    np.savez(cache/'eval.npz',z=z[n1:],y=y[n1:],e=e[n1:],v=v[n1:],p=p[base:],m0=m0[base:],m1=m1[base:],dr=c,pbar=z[:n0].mean())
    print('cache saved',flush=True)

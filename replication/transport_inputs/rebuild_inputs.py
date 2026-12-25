"""Optional record-level reconstruction from separately obtained public files.

Run with --help. Output files go to a fresh folder. The standard calculation in
empirical_transport.py reads only archived aggregates and does not refit these
models. The Criteo rebuild needs substantial memory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def criteo(path, out):
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == (
            '2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc')
    frame = pd.read_csv(path, dtype='float32')
    X = frame[[f'f{i}' for i in range(12)]].to_numpy()
    Z, D, Y = (frame[s].to_numpy().astype('int8') for s in ['treatment','exposure','visit'])
    del frame
    n = len(Z)
    assert n == 13979592 and not D[Z==0].any()
    rng = np.random.default_rng(3)
    fold = rng.integers(0,2,n)
    pred = np.zeros((n,4))
    for k in range(2):
        train, test = np.flatnonzero(fold!=k), np.flatnonzero(fold==k)
        tr1, tr0 = train[Z[train]==1], train[Z[train]==0]
        specs = [(train,Z),(tr1,D),(tr1,Y),(tr0,Y)]
        for col,(ids,label) in enumerate(specs):
            size = len(ids) if col==3 else min(len(ids),2_000_000)
            sample = rng.choice(ids,size,replace=False)
            model = HGB(max_iter=200,random_state=0).fit(X[sample],label[sample])
            pred[test,col] = model.predict_proba(X[test])[:,1]
    del X
    ps, d1, m1, m0 = pred.T
    score = (m1-m0)/np.maximum(d1,.001)
    high = score > np.median(score)
    z = np.clip(ps,.02,.98)
    Yscore = m1-m0+Z*(Y-m1)/z-(1-Z)*(Y-m0)/(1-z)
    Dscore = d1+Z*(D-d1)/z
    M = np.column_stack([Z*Y,(1-Z)*Y,Z*D,Z,1-Z,
        Z*Y/z-(1-Z)*Y/(1-z),Z*D/z,m1-m0,d1,Yscore,Dscore])
    for name, mask in [('low',~high),('high',high)]:
        row = M[mask]
        f = f'moments_clip0.02_{name}.npz'
        np.savez(out/f,mean=row.mean(0),covariance_of_mean=np.cov(row,rowvar=False,ddof=1)/len(row),n=len(row))
        with np.load(HERE/f) as ref:
            print(name,len(row),'max absolute difference in means',np.max(np.abs(row.mean(0)-ref['mean'])))

def ipinyou(bid, impression, out):
    import pandas as pd
    def read(path, cols, names):
        return pd.read_csv(path,sep='\t',header=None,quoting=3,
                           usecols=cols,dtype=str,compression='bz2').set_axis(names,axis=1)
    bids = read(bid,[0,16,18],['id','floor','bid'])
    imp = read(impression,[0,20],['id','pay'])
    assert bids.id.is_unique and imp.id.isin(bids.id).all()
    assert len(imp)==1395945 and imp.id.duplicated().sum()==552
    frame = bids.merge(imp.drop_duplicates('id'),on='id',how='left')
    assert (frame.bid.astype(float)==300).all()
    p, f = frame.pay.astype(float), frame.floor.astype(float)
    pay, won = p.to_numpy(), p.notna().to_numpy()
    floor = f.to_numpy()
    bind = won & (pay<=floor)
    cuts = [75,225]
    original = json.loads((HERE/'thresholds.json').read_text())
    data = dict(source=original['source'],bid=300,n=len(bids),wins=int(won.sum()),
                binding=int(bind.sum()),cutoffs=cuts,
                winning_payments_below=[int((won & (pay<c)).sum()) for c in cuts],
                binding_at_or_above=[int((bind & (floor>=c)).sum()) for c in cuts],
                losses_with_floor_above_bid=int(((~won) & (floor>300)).sum()))
    (out/'thresholds.json').write_text(json.dumps(data,indent=2)+'\n')
    assert data == original

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='New directory for output')
    parser.add_argument('--criteo',type=Path,help='Criteo v2.1 CSV.gz')
    parser.add_argument('--ipinyou',type=Path,nargs=2,metavar=('BID_BZ2','IMP_BZ2'))
    args = parser.parse_args()
    if not (args.criteo or args.ipinyou):
        parser.error('specify --criteo or --ipinyou or both')
    args.out.mkdir(exist_ok=False,parents=True)
    if args.criteo: criteo(args.criteo,args.out)
    if args.ipinyou: ipinyou(*args.ipinyou,args.out)

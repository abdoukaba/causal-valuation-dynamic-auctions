"""Sensitivity experiment from archived summary moments.

Run from the replication directory with OPENBLAS_NUM_THREADS=1. See
transport_inputs/README.md for the source records and the scenario choices.
"""
from pathlib import Path
import csv
import json
import numpy as np
from experiment import Model, RES
from verify_regions import Q, add, mul, F, U, bern, up

INPUTS = Path(__file__).resolve().parent / 'transport_inputs'
ETA = .90
BASE = np.array([.12, .25])

def criteo():
    """Conditional Gaussian multiplier calculation for the two fixed groups."""
    groups = []
    draws = []
    point = []
    for i, g in enumerate(['low', 'high']):
        with np.load(INPUTS / f'moments_clip0.02_{g}.npz', allow_pickle=False) as d:
            n, mu, cov = int(d['n']), d['mean'], d['covariance_of_mean']
        assert mu.shape == (11,) and cov.shape == (11,11)
        fit = mu[9] / mu[10]
        # Preserve joint covariance of all 11 moments, matching the original seed.
        boot = np.random.default_rng(20261102+i).multivariate_normal(
            mu,cov,size=10000,check_valid='raise')
        assert boot[:,10].min() > 0
        tau = boot[:,9] / boot[:,10]
        groups.append(dict(group=g, n=n, treatment=float(mu[3]),
            itt=float(mu[9]), exposure=float(mu[10]), effect=float(fit),
            se=float(tau.std(ddof=1)), ci95=np.quantile(tau,[.025,.975]).tolist(),
            raw=float((mu[0]/mu[3]-mu[1]/mu[4])/(mu[2]/mu[3]))))
        draws.append(tau)
        point.append(fit)
    assert sum(r['n'] for r in groups)==13979592
    point, draws = np.array(point), np.array(draws)
    centered = np.max(np.abs(draws-point[:,None]),axis=0)
    # Round up the empirical 95th percentile in units of winning value.
    r95 = float(np.quantile(.80*centered,.95,method='higher'))
    assert r95 < .0094
    vals = .04+.80*point
    assert np.max(np.abs(vals-BASE))+.0094 < .016
    stats = dict(groups=groups, high_over_low=float(point[1]/point[0]),
        ratio_ci95=np.quantile(draws[1]/draws[0],[.025,.975]).tolist(),
        intercepts=vals.tolist(), max_value_change_95=r95,
        fraction_in_rounded_band=float(np.mean(.80*centered<=.0094)))
    return vals, stats

def backgrounds():
    """Two endpoint imputations for floor-censored wins, with a top-coded loss bin."""
    d=json.loads((INPUTS/'thresholds.json').read_text())
    n, nw = d['n'], d['wins']
    assert d['losses_with_floor_above_bid']==0
    below = np.array(d['winning_payments_below'])
    uncertain = np.array(d['binding_at_or_above'])
    out = {}
    for name,c in [('paid',below),('low_rival',below+uncertain)]:
        probs = np.diff(np.r_[0,c,nw,n])/n
        assert np.all(probs>0) and np.isclose(probs.sum(),1)
        out[name]=probs
    return out

class TransferModel(Model):
    """Only encounter laws mix the endogenous law with the proxy."""
    def __init__(self, mechanism, H, eps, intercept, masses):
        super().__init__(regularizer='anchor',mechanism=mechanism,H=H,eps=eps)
        self.bg = np.zeros((2,9))
        self.bg[:,[1,4,7,8]]=masses[None,:]/2
        assert np.allclose(self.bg.sum(1),.5)
        self.rew += (intercept-BASE)[:,None,None,None]*(1-self.mark[...,0])

    def kernels(self,q):
        return super().kernels(ETA*q+(1-ETA)*self.bg)

def stability(rule):
    """Exact Bernstein contraction for the short-horizon sensitivity exercise."""
    # H=.15, epsilon=.20, one rival, normalized KL, multiplier one.
    a,r = ((Q('.26'),Q('.23375')) if rule=='first' else (Q('.225'),Q('.19375')))
    e, H, ep = Q('.016'), Q('.15'), Q('.20')
    a, r, p, t = a+4*e, r+2*e, Q('.2675')+4*e, Q('.2675')+2*e
    omega = r+t*t*(1+H)**2/(8*ep)
    L = [(a+2*H*omega)/(4*ep),-2*H*omega/(4*ep)]
    B = [(p+2*H*omega)/(4*ep),-2*H*omega/(4*ep)]
    w=[Q(1),Q(1)]
    g=mul(L,w)
    Y=add(g,U(g,H),mul([Q(2)],mul(B,F(w,H))))
    K=mul([Q('.90')],add(Y,F(Y,H),F(w,H)))
    n=len(K)-1
    bw=bern(w,n)
    assert min(bw)>0
    ratios=[x/y for x,y in zip(bern(K,n),bw)]
    k=Q(up(max(ratios)),1000)
    assert k<1
    # (I+F)(1+h) <= (1+H)w, equality at 0. Average w=3/2.
    dw=Q('.0094')*(1+H)/(2*ep*(1-k))
    return dict(bernstein=[str(z) for z in ratios],kappa=float(k),
                distance=float(dw),mean_bid_radius=float(Q('.20')*Q(3,2)*dw))

def run():
    vals, result = criteo()
    bg = backgrounds()
    result['background']={k:x.tolist() for k,x in bg.items()}
    result['stability']={r:stability(r) for r in ['first','second']}
    (RES/'transport_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    records=[]
    for rule in ['first','second']:
        for H,eps in [(1.,.12),(.15,.20)]:
            scenarios=[('paid',vals),('low_rival',vals)]
            # Re-solve at four corners. These runs illustrate sensitivity only.
            if eps==.12:
                for s,t in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                    scenarios.append(('paid', vals+.0094*np.array([s,t])))
            for name,intercept in scenarios:
                assert np.max(np.abs(intercept-BASE))<.016
                m=TransferModel(rule,H,eps,intercept,bg[name])
                q,_,_,st=m.solve()
                assert st['residual'] < 2e-8
                row=dict(rule=rule,H=H,eps=eps,background=name,low=intercept[0],
                    high=intercept[1],**{k:st[k] for k in ['avg_bid','profit','spend','wins','residual']})
                print(row,flush=True)
                records.append(row)
    with (RES/'transport_equilibria.csv').open('w',newline='') as f:
        out=csv.DictWriter(f, fieldnames=records[0].keys())
        out.writeheader()
        out.writerows(records)

if __name__=='__main__': run()

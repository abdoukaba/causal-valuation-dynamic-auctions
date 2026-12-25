import json, numpy as np, sys
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_grid import FOCAL, COMMIT, MULTS
R = {}
import glob
for f in [os.path.join(HERE, 'results', 'runs.jsonl')]:
    for l in open(f):
        d = json.loads(l); R[(d['e'], d['name'])] = {k: np.array(v) for k, v in d.items() if isinstance(v, list)}
CPA = np.array([100.0, 70.0, 90.0, 110.0, 60.0, 130.0, 120.0, 80.0, 70.0, 130.0, 100.0, 110.0, 120.0, 90.0, 60.0, 80.0, 130.0, 80.0, 110.0, 100.0, 90.0, 120.0, 60.0, 70.0, 120.0, 60.0, 90.0, 70.0, 100.0, 110.0, 130.0, 80.0, 120.0, 90.0, 70.0, 80.0, 100.0, 110.0, 60.0, 130.0, 90.0, 100.0, 110.0, 80.0, 60.0, 70.0, 130.0, 120.0])  # targets from the AuctionNet controller (sim.CPA)
for k, d in R.items():
    rc = d['cost'] / np.maximum(d['value'], 1e-9)
    d['score'] = d['value'] * np.where(rc > CPA, (CPA / np.maximum(rc, 1e-9)) ** 2, 1.0)
EPS = sorted(e for e in {e for e, _ in R} if (e, 'nosig') in R)
rng0 = np.random.default_rng(7); SETS = {q: set(rng0.choice(48, q, replace=False).tolist()) for q in (12, 24, 36)}
out = {}
def boot(fn, units, B=4000):
    rng = np.random.default_rng(1); v = []
    for _ in range(B):
        s = [units[i] for i in rng.integers(0, len(units), len(units))]
        x = fn(s)
        if np.isfinite(x): v.append(x)
    return np.percentile(v, [2.5, 97.5])
print('episodes with disclosure runs:', EPS)
for KEY, lab in [('value', 'expected conversions'), ('surplus', 'surplus = target CPA x expected conversions - spend'), ('cost', 'spend')]:
    rows = []
    for e in EPS:
        b, a = R[(e, 'nosig')][KEY], R[(e, 'std')][KEY]
        for j in FOCAL:
            if (e, f'pilot_{j}') in R and (e, f'hold_{j}') in R:
                p, h = R[(e, f'pilot_{j}')][KEY], R[(e, f'hold_{j}')][KEY]
                rows.append(dict(e=e, j=j, P=p[j]-b[j], A=a[j]-b[j], W=a[j]-h[j], S=(p-b).sum()-(p[j]-b[j])))
    P = np.array([r['P'] for r in rows]); A = np.array([r['A'] for r in rows]); W = np.array([r['W'] for r in rows]); S = np.array([r['S'] for r in rows])
    off = 1 - A.sum()/P.sum()
    ci = boot(lambda s: 1 - sum(r['A'] for r in s)/sum(r['P'] for r in s), rows)
    # episode-cluster bootstrap
    byE = [[r for r in rows if r['e'] == e] for e in EPS]
    cie = boot(lambda s: 1 - sum(r['A'] for g in s for r in g)/sum(r['P'] for g in s for r in g), byE)
    print(f'\n[{lab}]  n={len(rows)} (8 focal agents x {len(EPS)} episodes)')
    print(f'  pilot private gain P      mean {P.mean():8.2f}   >0 in {np.mean(P>0):.0%}')
    print(f'  full-rollout change A     mean {A.mean():8.2f}')
    print(f'  within-market gain W      mean {W.mean():8.2f}  (all have signal vs only j lacks it)')
    print(f'  offset 1 - sumA/sumP      {off:6.2f}   95% CI pairs {ci.round(2)}  episodes {cie.round(2)}')
    print(f'  pilot spillover on the 47 rivals (total) mean {S.mean():8.2f}')
    # adoption path for the same agents
    for q in (12, 24, 36):
        g, gfull = [], []
        for e in EPS:
            if (e, f'share_{q}') in R:
                d = R[(e, f'share_{q}')][KEY] - R[(e, 'nosig')][KEY]; dfull = R[(e, 'std')][KEY] - R[(e, 'nosig')][KEY]
                g += [d[i] for i in SETS[q]]; gfull += [dfull[i] for i in SETS[q]]
                na = [d[i] for i in range(48) if i not in SETS[q]]
        if g: print(f'  share {q:2d}/48: adopters gain {np.mean(g):8.2f} -> same agents at full rollout {np.mean(gfull):8.2f}  (kept {np.mean(gfull)/np.mean(g):.0%}); non-adopters {np.mean(na):7.2f}')
    tot_b = np.mean([R[(e,'nosig')][KEY].sum() for e in EPS]); tot_a = np.mean([R[(e,'std')][KEY].sum() for e in EPS])
    print(f'  market total: no signal {tot_b:10.1f}  all signal {tot_a:10.1f}')
print('\n[payment rule, standard market]')
for e in sorted({e for e, n in R if n == 'fp_std'}):
    b, f = R[(e, 'std')], R[(e, 'fp_std')]
    print(f'  ep {e}: 2nd price conv {b["value"].sum():7.1f} spend {b["cost"].sum():9.1f} surplus {b["surplus"].sum():9.1f} | 1st price conv {f["value"].sum():7.1f} spend {f["cost"].sum():9.1f} surplus {f["surplus"].sum():9.1f}')
for OBJ in ('score', 'surplus'):
  print(f'\n[commitment vs adaptation, objective = {OBJ}; standard market]')
  CE = sorted({e for e, n in R if n.startswith('commit')})
  for j in COMMIT:
      eps = [e for e in CE if all((e, f'commit_{j}_{m}') in R for m in MULTS) and (e, 'std') in R]
      if len(eps) < 2: continue
      ad = np.array([R[(e, 'std')][OBJ][j] for e in eps]); adv = np.array([R[(e, 'std')]['value'][j] for e in eps])
      G = np.array([[R[(e, f'commit_{j}_{m}')][OBJ][j] for m in MULTS] for e in eps])
      Gv = np.array([[R[(e, f'commit_{j}_{m}')]['value'][j] for m in MULTS] for e in eps])
      loo, loov, pick = [], [], []
      for k in range(len(eps)):
          o = [i for i in range(len(eps)) if i != k]; m = int(np.argmax(G[o].mean(0))); loo.append(G[k, m]); loov.append(Gv[k, m]); pick.append(MULTS[m])
      naive = G[:, MULTS.index(1.0)]
      print(f'  agent {j:2d} ({len(eps)} eps): adaptive {ad.mean():8.1f} [{adv.mean():5.1f} conv] | constant m=1 {naive.mean():8.1f} | tuned out-of-episode {np.mean(loo):8.1f} [{np.mean(loov):5.1f} conv, m={pick}] | best in hindsight {G.max(1).mean():8.1f}')
      print(f'       {OBJ} by m ' + ' '.join(f'{m}:{x:.0f}' for m, x in zip(MULTS, G.mean(0))))

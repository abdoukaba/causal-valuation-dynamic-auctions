"""Refinement and robustness of the pilot and rollout contrasts.

For each specification we solve the hidden-quality equilibrium, evaluate one campaign
informed at entry against it (pilot), and solve the equilibrium in which every campaign
is informed (rollout). We report bidder profit, seller receipts (spend) and total surplus
(gross value = profit + spend), each for the pilot, the rollout and the feedback.
Equilibria are computed fixed points of the projected game; uniqueness is certified only
at the benchmark (Section 5). Run from replication/.
"""
import csv, sys, time
import numpy as np
from scipy.special import logsumexp
from experiment import Model, RES

TOL = 1.e-10

class Spec(Model):
    """Benchmark model with an optional initial budget (ticks) and an optional
    reference that keeps a fixed abstention atom when the bid grid is refined."""
    def __init__(self, b0=None, atom=None, **kw):
        super().__init__(**kw)
        b0 = self.B if b0 is None else b0
        assert 1 <= b0 <= self.B
        self.b0 = b0
        P = self.P
        self.initial = np.zeros((self.B+1, P))
        if self.disclose: self.initial[b0, 0] = self.initial[b0, -1] = .5
        else: self.initial[b0, (P-1)//2] = 1
        if atom is not None:
            # abstention weight fixed at `atom`; remaining mass uniform on affordable positive bids
            n = self.feas.sum(1, keepdims=True) - 1
            lr = np.where(self.feas, np.log((1-atom)/np.maximum(n, 1)), -np.inf)
            lr[:, 0] = np.log(atom); lr[0, 0] = 0.
            self.logrho = lr

def contrast(rule, M=24, P=41, **kw):
    base = Spec(M=M, P=P, mechanism=rule, **kw)
    disc = Spec(M=M, P=P, mechanism=rule, disclose=True, **kw)
    q0, pi0, k0, s00 = base.solve(tol=TOL)
    _, s10 = disc.forward(k0, pi0)
    q1, pi1, _, s11 = disc.solve(tol=TOL)
    assert max(s00['residual'], s11['residual']) < TOL
    row = dict(rule=rule, M=M, P=P, **{k: v for k, v in kw.items()})
    for s in (s00, s10, s11): s['gross'] = s['profit'] + s['spend']
    for m in ('profit', 'spend', 'gross'):
        a, b, c = s00[m], s10[m], s11[m]
        row[f'{m}_hidden'] = a; row[f'{m}_pilot'] = b - a; row[f'{m}_rollout'] = c - a; row[f'{m}_feedback'] = c - b
    row['offset'] = 1 - row['profit_rollout']/row['profit_pilot']
    return row

REFINE = [(24, 41), (48, 81), (96, 161), (192, 321), (96, 41), (192, 41), (24, 161), (24, 321)]
ROBUST = ([dict(eps=e) for e in (.06, .08, .16, .24, .36)] +
          [dict(regularizer='anchor'), dict(regularizer='shannon')] +
          [dict(b0=b) for b in (12, 8, 4)] +
          [dict(H=h) for h in (.5, 2.)] +
          [dict(A=16, atom=1/9), dict(A=16)])

if __name__ == '__main__':
    which = sys.argv[1]
    rows = []
    jobs = [dict(M=m, P=p) for m, p in REFINE] if which == 'refine' else ROBUST
    for kw in jobs:
        for rule in ('first', 'second'):
            t = time.time(); r = contrast(rule, **kw); r['secs'] = round(time.time()-t, 1)
            print({k: (round(v, 7) if isinstance(v, float) else v) for k, v in r.items()
                   if k in ('rule', 'M', 'P', 'eps', 'regularizer', 'b0', 'H', 'A', 'atom', 'profit_pilot', 'profit_rollout', 'offset', 'secs')}, flush=True)
            rows.append(r)
            keys = sorted({k for x in rows for k in x})
            with (RES/{'refine':'grid_refinement.csv','robust':'robustness.csv'}[which]).open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

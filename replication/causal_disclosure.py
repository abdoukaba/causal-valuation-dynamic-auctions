"""Private disclosure at entry, first to one campaign and then to every campaign.

All values use monetary profit under regularized policies. Keep the nine bids,
17 budgets, H=1, epsilon=.12, fully endogenous encounters and uniform KL
reference fixed across all solves. The two grids change time and beliefs only.
Run from replication/ after experiment.py. No market data are used.
"""
import csv
import numpy as np
from experiment import Model, RES

TOL = 1.e-10
GRIDS = [(24, 41), (48, 81)]
OUT = RES / 'causal_disclosure.csv'


def known_type_check(model, q, pi, stats):
    """Independently evaluate the disclosed campaign without a belief grid.

    The first and last posterior nodes are absorbing. Rebuild the continuation
    for each true type and balance from payment probabilities, checking each
    supplied informed policy and accumulating monetary value backwards.
    """
    K, A, B = model.M, model.A, model.B
    u = np.zeros((2, B+1))
    v = np.zeros_like(u)
    balance = np.arange(B+1)
    debit = np.maximum(0, np.arange(A+2)-1)
    next_balance = np.maximum(balance[:, None] - debit, 0)
    for t in reversed(range(K)):
        marks = np.einsum('sarmj,rm->saj', model.mark, q[t])
        base = np.einsum('sarm,rm->sa', model.rew, q[t])
        def continuation(values):
            return base[:, None, :] + np.einsum(
                'saj,sbj->sba', marks, values[:, next_balance])
        score = continuation(u)
        tilted = np.exp(score/model.eps + model.logrho[None, :, :])
        normalizer = tilted.sum(-1, keepdims=True)
        p = tilted / normalizer
        assert np.allclose(p, pi[t][:, [0, -1], :].transpose(1, 0, 2),
                           rtol=0., atol=3.e-13)
        u = (1-model.arr)*u + model.arr*model.eps*np.log(normalizer[:, :, 0])
        v = (1-model.arr)*v + model.arr*np.sum(p*continuation(v), axis=2)
    assert abs(u[:, -1].mean() - (stats['profit']-model.eps*stats['kl'])) < 1.e-11
    assert abs(v[:, -1].mean() - stats['profit']) < 1.e-11
    return v[:, -1]


def decompose(rule, time_cells, belief_nodes):
    keys = dict(M=time_cells, P=belief_nodes, mechanism=rule)
    base = Model(**keys)
    disclosed = Model(**keys, disclose=True)
    q0, pi0, kernels0, s00 = base.solve(tol=TOL)
    # The informed bidder optimizes against q0, updating only its own policy
    # and initial belief. Entry state does not enter the backward recursion.
    # Its resulting output flow is deliberately NOT fed back to the market.
    _, s10 = disclosed.forward(kernels0, pi0)
    known10 = known_type_check(disclosed, q0, pi0, s10)
    q1, pi1, _, s11 = disclosed.solve(tol=TOL)
    known11 = known_type_check(disclosed, q1, pi1, s11)
    assert max(s00['residual'], s11['residual']) < TOL
    assert all(abs(s['spend']+s['mean_budget']-.40) < 1.e-11 for s in (s00,s10,s11))
    assert all(abs(s['posterior_variance']-.25) < 1.e-11 for s in (s10,s11))
    row = dict(mechanism=rule, time_cells=time_cells, belief_nodes=belief_nodes,
               residual_hidden=s00['residual'], residual_disclosed=s11['residual'])
    for s in (s00, s10, s11):
        s['gross'] = s['profit'] + s['spend']
        s['utility'] = s['profit'] - base.eps*s['kl']
    for metric in ('profit','gross','spend','wins','utility'):
        a, b, c = [s[metric] for s in (s00, s10, s11)]
        for label, x in zip(('hidden','tagged','all','direct','total','feedback'),
                            (a,b,c,b-a,c-a,c-b)):
            row[f'{metric}_{label}'] = x
    for label in ('direct','total','feedback'):
        assert abs(row[f'profit_{label}'] + row[f'spend_{label}']
                   - row[f'gross_{label}']) < 1.e-12
    assert row['utility_direct'] >= -1.e-12
    for i in range(2):
        row[f'profit_tagged_type{i}'] = known10[i]
        row[f'profit_all_type{i}'] = known11[i]
    return row


def verify(rows):
    with (RES/'equilibrium.csv').open() as f:
        archived = {r['mechanism']:r for r in csv.DictReader(f)
                    if int(r['positive_bids'])==8}
    assert len(rows)==len(GRIDS)*2
    for i, row in enumerate(rows):
        m, p = GRIDS[i//2]
        rule = ('first','second')[i%2]
        assert row['mechanism']==rule
        assert (int(row['time_cells']),int(row['belief_nodes'])) == (m,p)
        get = lambda k: float(row[k])
        assert max(get('residual_hidden'), get('residual_disclosed')) < TOL
        for metric in ('profit','gross','spend','wins','utility'):
            a,b,c,d,t,f = [get(f'{metric}_{k}') for k in
                           ('hidden','tagged','all','direct','total','feedback')]
            assert max(abs((b-a)-d), abs((c-a)-t), abs((c-b)-f), abs(d+f-t)) < 1.e-12
            if (m,p)==GRIDS[0] and metric in ('profit','spend','wins'):
                assert abs(a-float(archived[rule][metric])) < 2.e-8
                assert abs(c-float(archived[rule+'-disclosed'][metric])) < 2.e-8
        print(rule, m, p, *(f"{get('profit_'+k):+.10f}"
              for k in ('hidden','tagged','all','direct','total','feedback')), flush=True)


if __name__ == '__main__':
    import sys
    if not __debug__:
        raise RuntimeError('Run without -O')
    if '--check' not in sys.argv:
        rows = []
        for m,p in GRIDS:
            for rule in ('first','second'):
                row = decompose(rule,m,p)
                print(rule,m,p,{k:v for k,v in row.items() if k.startswith('profit')},flush=True)
                rows.append(row)
        verify(rows)
        with OUT.open('w',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with OUT.open() as f:
        verify(list(csv.DictReader(f)))

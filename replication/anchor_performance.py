"""Fixed-reference monetary incentives under both auction rules.

Run alongside experiment.py. These are deterministic calculations in the
finite projection. No equilibrium certificate is inferred from the residuals.
Optional ANCHOR_WORKERS sets the number of concurrent projection solves.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from experiment import Model

RESULTS = Path(__file__).resolve().parent / 'results'
DESIGNS = ('uniform','original','mix60','mix80','mix90','mix95','narrow025','narrow015')
TARGET = {'first':.10, 'second':.20}

def reference(m, design):
    """Return full-support affordable log prior, center, mixture weight and width."""
    target = TARGET[m.mechanism]
    if design == 'uniform':
        return m.logrho, None, 0., None
    if design.startswith('mix'):
        w = int(design[3:])/100
        peak = int(round(target/m.h))
        # A mixture weight w means total target mass w+(1-w)/number_affordable.
        targets = np.minimum(np.arange(m.B+1),peak)
        probs = (1-w)*np.exp(m.logrho)
        probs[np.arange(m.B+1),targets] += w
        assert np.allclose(probs[np.arange(m.B+1),targets],
                           w+(1-w)/m.feas.sum(1), atol=1e-14, rtol=0.)
        with np.errstate(divide='ignore'):
            return np.log(probs), target, w, None
    if design=='original':
        target, width = .10, .05
    else:
        width = int(design[len('narrow'):])/1000
    z = np.where(m.feas,-.5*((m.bids-target)/width)**2,-np.inf)
    return z-logsumexp(z,axis=1,keepdims=True), target, None, width

def solve(args):
    mechanism,design,eps = args
    m = Model(A=8,P=41,M=24,H=1.,eps=eps,mechanism=mechanism)
    m.logrho,center,mix,width = reference(m,design)
    rho = np.exp(m.logrho)
    assert np.allclose(rho.sum(1),1.,atol=1e-14,rtol=0.)
    assert np.all((rho>0)==m.feas)
    q,pi,kernels,stats = m.solve()
    out,check = m.forward(kernels,pi)
    for field in ('profit','spend','wins','posterior_variance','kl'):
        assert abs(check[field]-stats[field]) < 1e-12
    assert np.max(.5*np.abs(out-q).sum((1,2)))<2e-8
    # Conditional on an opportunity. Each time cell is equally likely.
    participation = float(out[:,:,1:].sum((1,2)).mean())
    assert 0<participation<=1 and 0<=stats['posterior_variance']<=.25+1e-12
    assert np.allclose(np.array(pi).sum(-1),1,atol=1e-12,rtol=0)
    # Symmetry: either one winner or two abstentions. The remaining discrepancy
    # is bounded by the projected response residual times expected opportunities.
    symwins = .5*m.arr*np.sum(1-out[:,:,0].sum(1)**2)
    assert abs(symwins-stats['wins']) <= m.arr*m.M*stats['residual']+1e-12
    ratio = stats['profit']/stats['monetary_br']
    assert 0<ratio<=1+1e-12 and stats['budget_identity']<1e-10
    return dict(mechanism=mechanism,reference=design,epsilon=eps,H=m.H,eta=1.,
                full_budget_target=center,mixture_weight=mix,width=width,
                full_budget_max_mass=float(np.max(rho[-1])),participation=participation,
                relative_profit=ratio,**stats)

def main():
    RESULTS.mkdir(exist_ok=True)
    jobs=list(product(('first','second'),DESIGNS,(.12,.11,.13)))
    n = int(os.environ.get('ANCHOR_WORKERS', '1'))
    with ProcessPoolExecutor(max_workers=n) as pool:
        rows=[]
        for r in pool.map(solve,jobs):
            print(r['mechanism'],r['reference'],r['epsilon'],
                  'profit %.6f, BR %.6f, share %.4f, residual %.2e' %
                  (r['profit'],r['monetary_br'],r['relative_profit'],r['residual']),flush=True)
            rows.append(r)
    assert len(rows)==len(jobs)
    previous = RESULTS/'regularizers.csv'
    if previous.is_file():
        with previous.open() as f:
            old={(a['mechanism'],a['regularizer']):a for a in csv.DictReader(f)}
        for r in rows:
            if r['epsilon']==.12 and r['reference'] in ('original','uniform'):
                prior=old[(r['mechanism'],'anchor' if r['reference']=='original' else 'uniform')]
                for key in ('profit','spend','monetary_br','gap','relative_profit'):
                    assert abs(float(prior[key])-r[key])<1e-12
    with (RESULTS/'anchor_performance.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()

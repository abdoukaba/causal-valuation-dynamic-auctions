"""Refinement of the 95% mixture and original Gaussian at the central case."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from anchor_performance import Model,reference,RESULTS

def solve(job):
    rule,design,grids=job
    M,P=grids
    mod=Model(A=8,M=M,P=P,H=1,eps=.12,mechanism=rule)
    mod.logrho=reference(mod,design)[0]
    q,pi,kernels,stats=mod.solve()
    row=dict(mechanism=rule,reference=design,epsilon=.12,H=1.,eta=1.,time_cells=M,belief_nodes=P,
             relative_profit=stats['profit']/stats['monetary_br'],**stats)
    assert row['budget_identity']<1e-10 and row['residual']<2e-8
    return row

if __name__=='__main__':
    jobs=product(['first','second'],['mix95','original'],[(24,41),(48,81),(96,161)])
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for r in pool.map(solve,jobs):
            print(r['mechanism'],r['reference'],r['time_cells'],r['profit'],r['relative_profit'],flush=True)
            rows.append(r)
    with (RESULTS/'refine_anchor.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

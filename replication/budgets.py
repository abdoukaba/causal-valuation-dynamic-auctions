"""Re-solve for alternative common initial budgets. Evaluate stationary targets against each solved flow."""
from experiment import Model,RES
from comparisons import save
import numpy as np

def main():
    rows=[]; commitments=[]
    for mech in ['first','second']:
        for B0 in [.10,.20,.40]:
            m=Model(mechanism=mech)
            m.initial*=0.
            m.initial[int(round(B0/m.h)),(m.P-1)//2]=1.
            q,pi,k,s=m.solve()
            targets=[]
            for j in range(m.A+1):
                act=np.minimum(np.arange(m.B+1),j)
                pol=np.tile(np.eye(m.A+1)[act][:,None,:],(1,m.P,1))
                _,stats=m.forward(k,[pol]*m.M)
                targets.append(stats['profit'])
                assert abs(stats['spend']+stats['mean_budget']-B0)<1.e-10
                commitments.append(dict(mechanism=mech,initial_budget=B0,target=m.bids[j],profit=stats['profit'],spend=stats['spend']))
            assert max(targets)<=s['monetary_br']+1e-10
            rows.append(dict(mechanism=mech,initial_budget=B0,profit=s['profit'],spend=s['spend'],
                             monetary_br=s['monetary_br'],gap=s['gap'],best_commitment=max(targets),
                             best_target=m.bids[np.argmax(targets)],residual=s['residual'],budget_identity=s['budget_identity']))
            print(rows[-1],flush=True)
            save('budgets.csv',rows)
            save('commitments.csv',commitments)
if __name__=='__main__':main()

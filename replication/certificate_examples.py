"""Numerical illustrations for the analytical comparison in the theoretical supplement."""
from experiment import Model,RES
from comparisons import save

def main():
    rows=[]
    for H,eps,regs in [(.15,.12,('uniform','anchor','shannon')),(1.,.65,('uniform',))]:
        for mech in ('first','second'):
            for reg in regs:
                model=Model(A=8,P=41,M=24,H=H,eps=eps,mechanism=mech,regularizer=reg)
                _,_,_,s=model.solve()
                rows.append(dict(H=H,epsilon=eps,mechanism=mech,regularizer=reg,positive_bids=model.A,
                                 budget_levels=model.B+1,belief_nodes=model.P,time_cells=model.M,
                                 profit=s['profit'],spend=s['spend'],monetary_br=s['monetary_br'],gap=s['gap'],
                                 posterior_variance=s['posterior_variance'],residual=s['residual'],
                                 iterations=s['iterations'],budget_identity=s['budget_identity']))
                print(rows[-1],flush=True)
                save('certificate_examples.csv',rows)
if __name__=='__main__':main()

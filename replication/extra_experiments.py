"""Reproduce the two certified examples and two additional 33-bid runs."""
from experiment import Model, RES
import json
def main():
    out=[]
    for mechanism in ['first','second']:
        m=Model(8,41,12,H=.05,eps=.96,mechanism=mechanism)
        _,_,_,s=m.solve()
        out.append(dict(mechanism=mechanism,H=.05,epsilon=.96,G=.32,**s))
    (RES/'certified_examples.json').write_text(json.dumps(out,indent=2))
    out=[]
    for mechanism in ['first','second']:
        m=Model(32,41,24,mechanism=mechanism)
        _,_,_,s=m.solve()
        out.append(dict(mechanism=mechanism,positive_bids=32,budget_levels=65,belief_nodes=41,time_cells=24,**s))
    (RES/'bid_refinement.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()

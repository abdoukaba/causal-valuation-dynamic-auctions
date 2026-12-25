"""One-auction posterior variance at a fixed opponent law and a fixed action.
'second' denotes the quality-adjusted critical-price rule.
"""
from experiment import Model,RES
import numpy as np
import csv
def main():
    rows=[]
    for rule in ['first','second']:
        game=Model(mechanism=rule)
        q,_,_,_=game.solve()
        pre=q[0]
        # Iterate over both feedback kernels while keeping this law unchanged.
        first,critical=[Model(mechanism=m).kernels(pre)[0] for m in ['first','second']]
        for i,bid in enumerate(game.bids):
            joint=0.5*critical[:,i,:] # type by observed mark, 0 is no win
            assert np.allclose(joint[:,0],0.5*first[:,i,0])
            assert np.allclose(joint[:,1:].sum(1),0.5*first[:,i,1:].sum(1))
            prob=joint.sum(0)
            post=np.divide(joint[1],prob,out=np.full_like(prob,.5),where=prob>0)
            win=prob[1:].sum()
            coarse=post.copy()
            if win>0: coarse[1:]=joint[1,1:].sum()/win
            v_win=prob@((coarse-.5)**2)
            v_price=prob@((post-.5)**2)
            increment=prob@((post-coarse)**2)
            assert abs(v_price-v_win-increment)<1.e-12
            assert abs(prob@post-.5)<1.e-12
            rows.append([rule,bid,win,v_win,v_price,increment])
            if i==4: print(rows[-1])
    with (RES/'information.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['rival_law','bid','win_probability','win_only_variance','price_included_variance','additional_variance'])
        out.writerows(rows)
if __name__=='__main__':main()

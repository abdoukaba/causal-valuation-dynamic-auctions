"""Reproducible, synthetic experiment; no external data. Python 3, NumPy/SciPy/Matplotlib.
Continuous-time model approximated by at most one arrival per time cell, linear
belief interpolation, exact hard allocation/payment on tick grids.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
from pathlib import Path
import csv, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'; RES.mkdir(exist_ok=True)
FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
class Model:
    def __init__(self,A=8,P=41,M=24,H=1.,eps=.12,mechanism='first',disclose=False,regularizer='uniform'):
        self.A=A; self.P=P; self.M=M; self.H=H; self.eps=eps; self.mechanism=mechanism
        self.h=.2/A; self.B=2*A; self.bids=np.arange(A+1)*self.h
        self.p=np.linspace(0,1,P); self.arr=-np.expm1(-H/M)
        self.feas=np.arange(self.B+1)[:,None]>=np.arange(A+1)[None,:]
        self.logrho=np.where(self.feas,-np.log(self.feas.sum(1,keepdims=True)),-np.inf)
        assert mechanism in ('first','second') and regularizer in ('uniform','anchor','shannon')
        self.regularizer=regularizer
        if regularizer=='anchor':
            # Fixed truncated Gaussian on affordable ticks. No dependence on the flow.
            weights=np.where(self.feas,-.5*((self.bids-.10)/.05)**2,-np.inf)
            self.logrho=weights-logsumexp(weights,axis=1,keepdims=True)
        if regularizer=='shannon':
            # The counting measure is unnormalized: utility adds epsilon times Shannon entropy.
            self.logrho=np.where(self.feas,0.,-np.inf)
        self.disclose=disclose
        self.initial=np.zeros((self.B+1,P))
        if disclose: self.initial[-1,0]=self.initial[-1,-1]=.5
        else: self.initial[-1,(P-1)//2]=1
        # mark 0 loss/abstain; j+1 win and payment j ticks
        self.mark=np.zeros((2,A+1,2,A+1,A+2))
        self.rew=np.zeros((2,A+1,2,A+1))
        self.score_shift=np.array([0,A//2]) # quality offset 0.10
        assert A%2==0 and P%2==1
        for s in range(2):
          for a in range(A+1):
            for r in range(2):
              for m in range(A+1):
                if a==0: w=0.
                elif m==0: w=1.
                else:
                    diff=a+self.score_shift[s]-m-self.score_shift[r]
                    w=1. if diff>0 else (.5 if diff==0 else 0.)
                pay=a if mechanism=='first' else (max(0,m+self.score_shift[r]-self.score_shift[s]) if m else 0)
                self.mark[s,a,r,m,0]=1-w
                if w:
                    assert 0<=pay<=a
                    self.mark[s,a,r,m,pay+1]=w
                    self.rew[s,a,r,m]=w*(.12+.13*s+.35*self.bids[m]-self.h*pay)
        assert np.allclose(self.mark.sum(-1),1)
    def kernels(self,q):
        # q actual joint regime and submitted bid
        l=np.einsum('sarmj,rm->saj',self.mark,q,optimize=True)
        rs=np.einsum('sarm,rm->sa',self.rew,q,optimize=True)
        r=(1-self.p[:,None])*rs[0]+self.p[:,None]*rs[1]
        mats=[]
        for a in range(self.A+1):
          ak=[]
          for j in np.flatnonzero(l[:,a,:].sum(0)>0.):
            p1=self.p*l[1,a,j]; w=p1+(1-self.p)*l[0,a,j]
            po=np.divide(p1,w,out=self.p.copy(),where=w>0)
            z=np.clip(po*(self.P-1),0,self.P-1); lo=np.floor(z).astype(int); hi=np.minimum(lo+1,self.P-1)
            rows=np.tile(np.arange(self.P),2)
            K=csr_matrix((np.r_[w*(1-z+lo),w*(z-lo)],(rows,np.r_[lo,hi])),shape=(self.P,self.P))
            ak.append((max(j-1,0),K,j))
          mats.append(ak)
        return l,r,mats
    def backward(self,kernels,monetary=False):
        V=np.zeros((self.B+1,self.P)); policies=[]; values=[V.copy()]
        for l,r,k in kernels[::-1]:
          Q=np.full((self.B+1,self.P,self.A+1),-np.inf)
          for a,marks in enumerate(k):
            v=np.zeros((self.B+1-a,self.P))
            for cost,K,j in marks:
                v+=(K@V[a-cost:self.B+1-cost].T).T
            Q[a:,:,a]=v+r[:,a]
          if monetary:
            U=Q.max(-1); action=Q.argmax(-1); pi=np.eye(self.A+1)[action]
          else:
            z=Q/self.eps+self.logrho[:,None,:]
            logz=logsumexp(z,axis=-1); U=self.eps*logz
            pi=np.exp(z-logz[:,:,None])
          V=(1-self.arr)*V+self.arr*U
          policies.append(pi); values.append(V.copy())
        return policies[::-1],values[::-1]
    def forward(self,kernels,policies):
        mu=self.initial.copy(); flows=[]; profit=spend=wins=kl=0.; beliefs=[]
        for (l,r,k),pi in zip(kernels,policies):
          m=mu[:,:,None]*pi
          q1=np.einsum('bpa,p->a',m,self.p)
          q0=np.einsum('bpa,p->a',m,1-self.p)
          flows.append(np.stack([q0,q1])); beliefs.append(float(np.sum(mu*(self.p-.5)**2)))
          after=np.zeros_like(mu)
          profit+=self.arr*np.sum(m*r[None,:,:])
          lograt=np.zeros_like(pi); np.log(pi,out=lograt,where=pi>0)
          lograt-=np.where(self.feas[:,None,:],self.logrho[:,None,:],0.)
          kl+=self.arr*np.sum(m*lograt)
          for a,marks in enumerate(k):
            for cost,K,j in marks:
              u=m[a:,:,a]
              moved=(K.T@u.T).T
              after[a-cost:self.B+1-cost]+=moved
              if j>0:
                wins+=self.arr*moved.sum(); spend+=self.arr*cost*self.h*moved.sum()
          mu=(1-self.arr)*mu+self.arr*after
          assert abs(mu.sum()-1)<1e-9 and mu.min()>-1e-12
        return np.array(flows),dict(profit=profit,spend=spend,wins=wins,kl=kl,posterior_variance=float(np.sum(mu*(self.p-.5)**2)),mean_budget=float(np.sum(mu*np.arange(self.B+1)[:,None]*self.h)))
    def solve(self,init='uniform',tol=2e-8):
        if init=='uniform': q=np.full((self.M,2,self.A+1),.5/(self.A+1))
        else:
            q=np.zeros((self.M,2,self.A+1)); q[:,:,0 if init=='zero' else -1]=.5
        for it in range(1,151):
            kernels=[self.kernels(qt) for qt in q]
            pi,v=self.backward(kernels)
            out,stats=self.forward(kernels,pi)
            res=.5*np.max(np.abs(out-q).sum((1,2)))
            if res<tol: break
            q=.5*q+.5*out
        else: raise ArithmeticError(f'Did not converge, residual = {res}')
        assert np.allclose(out.sum(axis=-1),.5,atol=2e-10,rtol=0.)
        mon,vm=self.backward(kernels,monetary=True)
        _,br=self.forward(kernels,mon)
        stats.update(residual=res,iterations=it,monetary_br=br['profit'],gap=br['profit']-stats['profit'],avg_bid=float(np.mean(np.sum(out*self.bids[None,None,:],axis=(1,2)))),budget_identity=abs(stats['mean_budget']+stats['spend']-np.sum(self.initial*np.arange(self.B+1)[:,None]*self.h)))
        utility=stats['profit']-self.eps*stats['kl']
        assert abs(utility-(self.initial*v[0]).sum())<1.e-10
        assert abs(br['profit']-(self.initial*vm[0]).sum())<1.e-10
        assert stats['gap']>=-1.e-10 and stats['budget_identity']<1.e-10
        if self.regularizer=='shannon': stats['entropy']=-stats.pop('kl')
        return q,pi,kernels,stats
    def finite(self,q,pi,kernels,N,reps=30,seed=20261214):
        # Actual simultaneous pair auctions, exact posterior using MFG likelihood;
        # conditional on own history, not claiming exact finite-N posterior.
        rng=np.random.default_rng(seed); rows=[]
        for rep in range(reps):
            s=rng.integers(0,2,N); b=np.full(N,self.B,dtype=int); p=s.astype(float) if self.disclose else np.full(N,.5)
            pay_total=profit=wins=0.; observed=np.zeros_like(q); nobs=np.zeros(self.M)
            for t in range(self.M):
                l=kernels[t][0]
                for _ in range(rng.poisson(N*self.H/(2*self.M))):
                    i=int(rng.integers(N)); j=int(rng.integers(N-1)); j+=j>=i
                    ids=np.array([i,j]); z=p[ids]*(self.P-1); lo=np.floor(z).astype(int); hi=np.minimum(lo+1,self.P-1)
                    pol=pi[t][b[ids],lo]*(1-z+lo)[:,None]+pi[t][b[ids],hi]*(z-lo)[:,None]
                    act=np.sum(np.cumsum(pol,axis=1)<rng.random((2,1)),axis=1).clip(0,self.A)
                    assert np.all(act<=b[ids])
                    for u in range(2): observed[t,s[ids[u]],act[u]]+=1
                    nobs[t]+=2
                    score=act+self.score_shift[s[ids]]; score=np.where(act>0,score,-1)
                    mark=np.zeros(2,dtype=int)
                    if act.any():
                        w=int(rng.choice(np.flatnonzero(score==score.max())))
                        loser=1-w; win=ids[w]
                        cost=act[w] if self.mechanism=='first' else (max(0,score[loser]-self.score_shift[s[win]]) if act[loser]>0 else 0)
                        assert 0<=cost<=act[w]<=b[win]
                        b[win]-=cost; mark[w]=cost+1
                        pay_total+=cost*self.h; wins+=1
                        profit+=.12+.13*s[win]+.35*self.bids[act[loser]]-cost*self.h
                    for u in range(2):
                        v=ids[u]; ell=l[:,act[u],mark[u]]; den=(1-p[v])*ell[0]+p[v]*ell[1]
                        if den>0: p[v]=p[v]*ell[1]/den
                assert np.all(b>=0)
            assert abs(pay_total/N+np.mean(b)*self.h-.4)<1e-8
            rows.append([profit/N,pay_total/N,wins/N,np.mean((p-.5)**2)])
        x=np.array(rows)
        self.replications=x
        return x.mean(0),x.std(0,ddof=1)/np.sqrt(reps)
def main():
    rows=[]; saved={}
    for mech in ['first','second']:
      for A,P,M in [(4,21,16),(8,41,24),(16,81,48)]:
        model=Model(A,P,M,mechanism=mech)
        q,pi,k,st=model.solve()
        row=dict(mechanism=mech,positive_bids=A,budget_levels=2*A+1,belief_nodes=P,time_cells=M,epsilon=model.eps,H=model.H,**st)
        print(row,flush=True);rows.append(row)
        if A==8: saved[mech]=(model,q,pi,k,st)
      model=Model(8,41,24,mechanism=mech,disclose=True)
      q,pi,k,st=model.solve()
      print('disclosure',mech,st,flush=True)
      rows.append(dict(mechanism=mech+'-disclosed',positive_bids=8,budget_levels=17,belief_nodes=41,time_cells=24,epsilon=.12,H=1.,**st))
      model,q,pi,k,st=saved[mech]
      for init in ['zero','high']:
          q2,_,_,s2=model.solve(init)
          print('start',mech,init,s2['residual'],.5*np.max(np.abs(q-q2).sum((1,2))), flush=True)
          with (RES/'starts.jsonl').open('a') as f:f.write(json.dumps(dict(mechanism=mech,start=init,residual=s2['residual'],distance=.5*np.max(np.abs(q-q2).sum((1,2)))))+'\n')
    with (RES/'equilibrium.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys()); wr.writeheader();wr.writerows(rows)
    sims=[]; raw=[]
    for mech,(model,q,pi,k,st) in saved.items():
      for N in [128,512,2048]:
        avg,se=model.finite(q,pi,k,N)
        row=dict(mechanism=mech,N=N,reps=30,profit=avg[0],profit_se=se[0],spend=avg[1],spend_se=se[1],wins=avg[2],wins_se=se[2],posterior_variance=avg[3],posterior_variance_se=se[3])
        print('finite',row,flush=True);sims.append(row)
        for rep,values in enumerate(model.replications):
            raw.append([mech,N,rep+1]+list(values))
    with (RES/'finite_replications.csv').open('w') as f:
        wr=csv.writer(f); wr.writerow(['mechanism','N','replication','profit','spend','wins','posterior_variance']); wr.writerows(raw)
    with (RES/'finite.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=sims[0].keys());wr.writeheader();wr.writerows(sims)
if __name__=='__main__':
    (RES/'starts.jsonl').unlink(missing_ok=True)
    main()

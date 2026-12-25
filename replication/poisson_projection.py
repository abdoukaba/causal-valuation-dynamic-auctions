"""Forward diagnostic under deployed interpolation, for Online Resource 1B.

The policy and update likelihood are frozen at the original 24 x 41 solution.
Conditional on true type, integrate the Poisson forward equation twice. In one
evaluation the true rival input is the frozen projected conjecture. In the
other the actual type/bid distribution of the deploying population evolves
in continuous time. The latter is not a recomputed optimal policy.
"""
import numpy as np
from experiment import Model
from comparisons import save

def evaluate(model,q,pi,kernels,P,steps):
    assert (P-1)%(model.P-1)==0 and model.H==1
    grid=np.linspace(0,1,P); N=model.B+1; A=model.A+1
    mu=np.zeros((2,2,N,P));mu[:,:,-1,(P-1)//2]=.5
    profit=np.zeros(2); maxdist=0
    dt=model.H/(model.M*steps)
    x=grid*(model.P-1); low=x.astype(int); high=np.minimum(low+1,model.P-1)
    w=(x-low)[:,None]
    for j in range(model.M):
        pol=(1-w)*pi[j][:,low]+w*pi[j][:,high]
        L=kernels[j][0]
        trans=[]
        for a,z in zip(*np.where(L.sum(0)>0)):
            cost=max(z-1,0)
            p1=grid*L[1,a,z]; den=(1-grid)*L[0,a,z]+p1
            post=np.divide(p1,den,out=grid.copy(),where=den>0)
            t=np.clip(post*(P-1),0,P-1); lo=t.astype(int); hi=np.minimum(lo+1,P-1)
            offset=(np.arange(a,N)-cost)[:,None]*P
            trans.append((a,z,(t-lo)[None,:],(lo+offset).ravel(),(hi+offset).ravel()))
        def rhs(m):
            nonlocal maxdist
            v=m[...,None]*pol
            bids=v.sum((2,3))
            actual=np.stack([q[j],bids[1]])
            maxdist=max(maxdist,.5*np.abs(q[j]-bids[1]).sum())
            reward=np.einsum('sarm,drm,dsa->d',model.rew,actual,bids)
            lk=np.einsum('sarmz,drm->dsaz',model.mark,actual)
            assert np.allclose(lk[0],L,rtol=0,atol=1.e-10)
            after=np.zeros((4,N*P))
            for a,z,f,ix,iy in trans:
                mass=(v[:,:,a:,:,a]*lk[:,:,a,z,None,None]).reshape(4,N-a,P)
                l=(mass*(1-f)).reshape(4,-1); h=(mass*f).reshape(4,-1)
                for k in range(4):
                    after[k]+=np.bincount(ix,l[k],minlength=N*P)+np.bincount(iy,h[k],minlength=N*P)
            return after.reshape(m.shape)-m,reward
        for _ in range(steps):
            k1,r1=rhs(mu)
            k2,r2=rhs(mu+.5*dt*k1)
            k3,r3=rhs(mu+.5*dt*k2)
            k4,r4=rhs(mu+dt*k3)
            mu+=dt*(k1+2*k2+2*k3+k4)/6
            profit+=dt*(r1+2*r2+2*r3+r4)/6
            assert np.allclose(mu.sum((2,3)),.5,rtol=0,atol=1e-10)
            assert mu.min()>-1e-10
    return dict(mechanism=model.mechanism,nodes=P,steps_per_cell=steps,frozen=profit[0],
                endogenous=profit[1],difference=profit[1]-profit[0],max_rk_stage_tv=maxdist)

if __name__=='__main__':
    data=[]
    for rule in ('first','second'):
        m=Model(mechanism=rule)
        q,pi,k,st=m.solve()
        for P,s in [(161,1),(321,1),(321,2),(641,2)]:
            v=evaluate(m,q,pi,k,P,s)
            data.append(v)
            print(v,flush=True)
    save('poisson_projection.csv',data)

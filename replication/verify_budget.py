"""Directed integer certificate for the continuous-time auction with 8 budget ticks.
Bids 0:8, no exogenous private signal, two equiprobable latent types.
See the subsection on the smaller initial budget for the proof.
All probability boxes are conditional on type. Calendar slabs run left to right.
Use Python with assertions enabled. Set SHARP_WORKERS to adjust parallelism.
Run with Python 3 and numpy. All economic quantities use units of 10^-7.
Only the proposal of a positive verification vector uses floating point.
"""
import numpy as np
Q=10_000_000
N,B=9,9
H_MIN=990    # lower bound on horizon, in thousandths
ok=np.arange(B)[:,None]>=np.arange(N)
diag=np.eye(N,dtype=bool)
valid=ok[:,:,None]&ok[:,None,:]

def rat(x,y,up=True):
    return -((-x)//y) if up else x//y

def mul(x,y,up=True):
    return rat(x*y,Q,up)

def div(x,y,up=True):
    return rat(x*Q,y,up)

def exp(x,up=True):
    """For nonnegative a=abs(x)/8 <= 1, use Taylor with remainder
    at most 3/13! < 1 unit, then raise to the eighth power or invert."""
    x=np.asarray(x,dtype=np.int64)
    assert np.abs(x).max()<=8*Q
    larger=(x>=0)==up
    a=(abs(x)+7*larger)//8
    ans=Q
    for j in range(12,0,-1):
        ans=Q+(a*ans+(Q*j-1)*larger)//(Q*j)
    ans=ans+larger
    for _ in range(3):
        ans=(ans*ans+(Q-1)*larger)//Q
    return np.where(x>=0,ans,div(Q,ans,up))

def log(x,up=True):
    a=x*0-6*Q;b=x*0+6*Q
    assert (x>=exp(a)).all() and (x<=exp(b,False)).all()
    for _ in range(28):
        z=(a+b)//2
        test=exp(z,not up)<x
        a=np.where(test,z,a);b=np.where(test,b,z)
    return b if up else a

def root(x):
    assert x.min()>=0 and x.max()<100*Q
    a=x*0;b=x*0+10*Q
    for _ in range(27):
        z=(a+b)//2
        test=z*z<x*Q
        a=np.where(test,z,a);b=np.where(test,b,z)
    return b

def bound(x,l,h,up=True):
    """Extremize interval-simplex expectation in the last axis."""
    if up:return -bound(-x,l,h,False)
    assert np.abs(x).max()<25*Q
    x,l,h=np.broadcast_arrays(x,l,h)
    order=x.argsort(axis=-1)
    avail=np.take_along_axis(h-l,order,axis=-1)
    added=np.clip(Q-l.sum(-1,keepdims=True)-avail.cumsum(-1)+avail,0,avail)
    ans=(l*x).sum(-1)+(np.take_along_axis(x,order,axis=-1)*added).sum(-1)
    return ans//Q

def san(l,h):
    assert np.all(l>=0) and np.all(h<=Q) and np.all(h>=l)
    assert (l.sum(-1)<=Q).all() and (h.sum(-1)>=Q).all()

S=Q
A=np.arange(9,dtype=np.int64)
OK=ok
OFF=1-diag.astype(np.int64)
def up(x,d):return rat(x,d)
def mulup(x,y):return mul(x,y)
def ex(x,hi):return exp(x,hi)
def mn(c,l,h):return bound(c,l,h,False)
def mx(c,l,h):return bound(c,l,h)
def blend(x,y,cl,ch,hi):
    a=x*S+(y-x)*cl;b=x*S+(y-x)*ch
    return up(np.maximum(a,b),S) if hi else np.minimum(a,b)//S
class Proof:
  def __init__(self,rule='first',anchor='uniform',emin=120,emax=120,endog=1000,H=1000,n=16,pert=0,omega=950):
    assert rule in ('first','second') and anchor in ('uniform','G0')
    assert 100<=emin<=emax<=150 and 900<=endog<=1000 and H_MIN<=H<=1100
    assert 0<=pert<=250 and 6<=n<=100 and 750<=omega<=1000
    self.rule=rule; self.n=n; self.H=H*10000
    self.e=emin*10000; self.E=emax*10000; self.eta=endog*10000
    self.dt=up(self.H,n); self.cl=S-ex(-((H_MIN*10000)//n),1); self.ch=S-ex(-self.dt,0)
    self.omega=omega*10000+(S-omega*10000)*np.minimum(np.arange(B),8)//8
    la=dict(uniform=0*A,G0=-(A-4)**2*(S//8))[anchor]
    self.rl,self.rh=ex(la,False),ex(la,True)
    assert self.rl.min()>0
    s,a,r,m=np.ix_(np.arange(2),A,np.arange(2),A)
    wins=np.where(a==0,0,np.where(m==0,2,1+np.sign((a+4*s)-(m+4*r))))
    pay=a+0*wins if rule=='first' else np.where(m==0,0,np.maximum(m+4*(r-s),0))+0*wins
    pay=np.where(wins>0,pay,0)
    g=(120000+130000*s+8750*m-25000*pay)*wins*5
    self.gl,self.gh=g-wins*pert*5,g+wins*pert*5
    self.pay,self.wins=pay,wins
    self.mark=np.concatenate([(2-wins)[...,None], (pay[...,None]==A)*wins[...,None]],axis=-1)
    assert np.all(self.mark.sum(-1)==2)
    self.post=np.maximum(np.arange(B)[:,None]-np.r_[0,A][None,:],0)
    self.at=np.maximum(np.arange(B)[None,:,None,None,None]-pay[:,None],0)
    self.ss=np.arange(2)[:,None,None,None,None]
  def lo(self,c):
    t=mn(c,self.ql,self.qu)
    z=t+(c.min(-1)-t)*(S-self.eta)//S
    return z.sum(-1)//2
  def hi(self,c): return -self.lo(-c)
  def rec(self,q,hi=False):
    v=q[:,:,None,None,None]*(2-self.wins[:,None])+q[self.ss,self.at]*self.wins[:,None]
    return up(v,2) if hi else v//2
  def pol(self,lower,hi=False):
    a=-lower*S
    z=np.minimum(a//self.e,a//self.E) if hi else np.maximum(up(a,self.e),up(a,self.E))
    z=np.where(valid,z,0)
    bad=(abs(z)>8*S).any(-1) 
    t=ex(np.clip(z,-8*S,8*S),not hi)
    assert t.max()<=4000*S and self.rh.max()<11*S//10
    assert self.rh.max()<=2*S
    den=(t*(self.rl if hi else self.rh)*OK[:,None,:]).sum(-1)
    assert den.min()>=S
    ans=np.minimum(S,up(self.rh*S,den//S)) if hi else self.rl*S//up(den,S) 
    return np.where(bad,S if hi else 0,ans)*OK
  def pp(self,L):
    pl=self.pol(L).min(0)
    k=np.arange(5)[:,None,None,None]
    Lu=-(((4-k)*L[0]+k*L[1])//4)
    ph=self.pol(np.maximum(Lu[1:],Lu[:-1]).swapaxes(-1,-2),True).max(0)
    san(pl,ph)
    return pl,ph
  def ls(self,gl,gh):
    # Ratio of the affordable and full partition functions.
    l=ex(np.minimum(gl*S//self.e,gl*S//self.E),False)
    h=ex(np.maximum(up(gh*S,self.e),up(gh*S,self.E)),True)
    lo=l*self.rl//S;hi=mulup(h,self.rh)
    x=lo@OK.T; y=hi@OK.T
    z=x+hi@(~OK).T; w=y+lo@(~OK).T
    # Probability head of the full menu, divided by its reference probability.
    a=div(x,z,False);b=div(y,w)
    l0=a*self.rl.sum()//(OK@self.rh)
    u0=up(b*self.rh.sum(),OK@self.rl)
    t=log(l0,False);r=log(u0,True)
    return np.minimum(t*self.e,t*self.E)//S,up(np.maximum(r*self.e,r*self.E),S)
  def setq(self,ql,qu):
    self.ql,self.qu=ql,qu
    self.l=ql*self.eta//S;self.u=S-(S-qu)*self.eta//S
    san(self.l,self.u)
  def interval(self,ql,qu):
    # Work in remaining time and store outputs in calendar order.
    lo=hi=np.zeros((2,B),dtype=np.int64)
    d=0;self.env=[];self.polbox=[]
    for i in range(self.n):
        self.setq(ql[-i-1],qu[-i-1])
        grl,grh=self.lo(self.gl),self.hi(self.gh)
        dl,du=self.ls(grl,grh)
        dl[:,8:]=du[:,8:]=0
        my=grl[:,None,:,None]-grh[:,None,None,:]
        l=lo-mulup(self.dt,14*S//10);u=hi+mulup(self.dt,14*S//10)
        for _ in range(5):
            al=self.lo(self.rec(l));au=self.hi(self.rec(u,1))
            low=np.minimum(my,my+al[:,:,:,None]-au[:,:,None,:])*OFF
            pl=self.pol(low);ph=self.pol(-low.swapaxes(-1,-2),True)
            san(pl,ph)
            x=blend(lo,dl+mn(al,pl,ph),self.cl,self.ch,False)
            y=blend(hi,du+mx(au,pl,ph),self.cl,self.ch,True)
            l=np.maximum(l,np.minimum(x,lo));u=np.minimum(u,np.maximum(y,hi))
            assert (l<=u).all() and (x<=y).all()
        assert np.abs(l).max()<2*S and np.abs(u).max()<2*S
        c=self.gl[:,None]+self.rec(l);f=self.gh[:,None]+self.rec(u,True)
        dif=c[:,:,:,None,:,:]-f[:,:,None,:,:,:]
        lb=self.lo(dif)*OFF
        dd=self.hi(-dif[1]-dif[0].swapaxes(1,2))*OFF
        dia=np.maximum(dd,dd.swapaxes(1,2))
        dmax=(dia*valid).max((1,2))
        p0,p1=self.pp(lb)
        vl=self.lo(c[1]-f[0]);vh=self.hi(f[1]-c[0])
        def vari(d,p0,p1):
            v=up((dmax+d)**2,4*S)
            for k in (3,5,6,7,8):
                cen=(dmax*k//10)[:,None]
                er=np.maximum(abs(vl-cen),abs(vh-cen))+up(d,2)
                v=np.minimum(v,mx(mulup(er,er),p0,p1))
            es=mulup(dia+d*OFF,dia+d*OFF)
            return np.minimum(v,up(mx(mx(es,p0[:,None],p1[:,None]),p0,p1),2))
        d+=up(vari(0,p0,p1).max()*self.dt,2*self.e)
        assert 0<=d<S
        lift=up(d,4)*OFF
        pl,ph=self.pp(lb-lift)
        lh=(self.lo(dif[:,-1].sum(0))//2)*OFF-lift
        plh=self.pol(lh)[-1];phh=self.pol(-lh.T,True)[-1]
        san(plh,phh)
        self.polbox.insert(0,(pl,ph,plh,phh))
        self.env.insert(0,(c,f,d,vari(d,pl,ph),l,u))
        lo,hi=x,y
  def occupancy(self):
    # B+1 states including an extra top node B for no previous arrival.
    pl,ph,p0l,p0h=map(np.array,zip(*self.polbox))
    pl=np.concatenate([pl,p0l[:,None]],axis=1)
    ph=np.concatenate([ph,p0h[:,None]],axis=1)
    c=np.arange(B)[None,:,None,None,None]
    out=self.wins[:,None]*(self.pay[:,None]==c)
    out[:,0]+=2-self.wins
    assert (out.sum(1)==2).all()
    out=out*(S//2)
    transition=[]
    idx=np.minimum(np.arange(B+1),B-1)[None,None,:]-np.arange(B+1)[None,:,None]
    invalid=(idx<0)|(np.arange(B+1)[None,:,None]==B)
    idx=np.maximum(idx,0)
    for i in range(self.n):
        self.setq(self.inputs[0][i],self.inputs[1][i])
        tl,th=self.lo(out),self.hi(out)
        il=np.where(invalid[...,None],0,tl[np.arange(2)[:,None,None],idx])
        ih=np.where(invalid[...,None],0,th[np.arange(2)[:,None,None],idx])
        l=mn(il,pl[i],ph[i])
        h=mx(ih,pl[i],ph[i])
        san(l.swapaxes(1,2),h.swapaxes(1,2))
        transition.append((l,h))
    self.occ=[];lower=[];upper=[]
    lo=np.zeros((2,B+1),dtype=np.int64);lo[:,-1]=S;hi=lo.copy()
    # Transition axes: true type, destination budget, source budget.
    for i,(l,h) in enumerate(transition):
        left=np.maximum(0,lo-self.dt)
        right=np.minimum(S,hi+self.dt)
        for _ in range(5):
            outlo=mn(l,left[:,None,:],right[:,None,:])
            outhi=mx(h,left[:,None,:],right[:,None,:])
            x=blend(lo,outlo,self.cl,self.ch,False)
            y=blend(hi,outhi,self.cl,self.ch,True)
            left=np.maximum(left,np.minimum(x,lo))
            right=np.minimum(right,np.maximum(y,hi))
            san(left,right)
        self.occ.append((left,right))
        lower.append(mn(pl[i].T,left[:,None,:],right[:,None,:]))
        upper.append(mx(ph[i].T,left[:,None,:],right[:,None,:]))
        lo=x;hi=y
    self.pmin,self.pmax=map(lambda x:x.transpose(0,1,3,2),map(np.array,zip(*transition)))
    self.pmin=self.pmin.min(0);self.pmax=self.pmax.max(0)
    san(self.pmin,self.pmax)
    return np.array(lower),np.array(upper)
  def trap(self,steps=9):
    ql=np.zeros((self.n,2,9),dtype=np.int64);qu=ql+S
    for _ in range(steps):
        self.inputs=(ql,qu)
        self.interval(ql,qu)
        x,y=self.occupancy()
        ql=np.maximum(x,ql);qu=np.minimum(y,qu)
        san(ql,qu)
    assert ql.min()>0
    self.box=(ql,qu)
  def assess(self):
    vals=[]
    for i,(c,f,d,vb,lv,uv) in enumerate(self.env):
        self.setq(self.inputs[0][i],self.inputs[1][i])
        cp=(self.l+self.u)*S//(self.l+self.u).sum(1,keepdims=True)
        cp[:,0]+=S-cp.sum(-1)
        # Project the two first-price marks before bounding their continuations.
        markc=self.mark*S-(self.mark*cp[None,None,:,:,None]).sum(3,keepdims=True)
        assert np.all(np.abs(markc)<=2*S)
        vlo=lv[:,self.post]-d;vhi=uv[:,self.post]
        pos=np.maximum(markc,0);neg=np.minimum(markc,0)
        def project(p,v):return np.einsum('sarmz,sbz->sbarm',p,v)
        clo=(project(pos,vlo)+project(neg,vhi))//(2*S)
        chi_u=up(project(pos,vhi)+project(neg,vlo),2*S)
        def project_alpha(base):
            if self.rule=='second':
                l=c-d-base; h=f-base
                cen=((l+h)*cp).sum(-1,keepdims=True)//(2*S)
                return l-cen,h-cen
            gl=self.gl[:,None]-base
            gh=self.gh[:,None]-base
            return gl-up((gh*cp).sum(-1,keepdims=True),S)+clo,gh-(gl*cp).sum(-1,keepdims=True)//S+chi_u
        info=np.full((2,N),S,dtype=np.int64)
        if self.rule=='first':
            win=self.wins*(S//2)
            lower=mn(win,self.ql,self.qu)
            upper=mx(win,self.ql,self.qu)
            lower=lower+(win.min(-1)-lower)*(S-self.eta)//S
            upper=upper+up((win.max(-1)-upper)*(S-self.eta),S)
            gap=np.maximum(0,(lower-upper[...,::-1]).max(-1))
            info-=self.lo((self.wins==1)*S)+gap*gap//S
        info[:,0]=0
        pl,ph,plh,phh=self.polbox[i]
        chi=mx(info[:,None,:],pl,ph).max()
        pip=(pl+ph)*S//(pl+ph).sum(-1,keepdims=True)
        cb=((c+f-d)*pip[None,:,:,None,None]).sum(2)//(2*S)
        l,h=project_alpha(cb[:,:,None,:,:])
        def sq(l,h):
            t=np.maximum(abs(l),abs(h))
            assert t.max()<4*S
            return self.hi(mulup(t,t))
        a=div(mx(sq(l,h),pl,ph),self.omega);a[:,0]=0
        a0=mx(sq(l[:,-1].sum(0)//2,up(h[:,-1].sum(0),2)),plh,phh)
        avg=up(mx(np.c_[a,[a0,a0]],*self.occ[i]).sum(),2)
        J=div(root(avg),self.e)
        middle=(self.pmin[:,-1,:B]+self.pmax[:,-1,:B])
        middle=middle*S//middle.sum(1,keepdims=True)
        wb=(cb*middle[:,:,None,None]).sum(1)//S
        wb=wb*8//10
        l,h=project_alpha(wb[:,None,None,:,:])
        low=mn(l.swapaxes(2,4),pl[:,None,None,:],ph[:,None,None,:]).swapaxes(-1,-2)
        high=mx(h.swapaxes(2,4),pl[:,None,None,:],ph[:,None,None,:]).swapaxes(-1,-2)
        wc=sq(low,high)
        wc=np.c_[wc,wc[:,-1]]
        t=up((i+1)*self.H,self.n)
        count=ex(-t,False)
        reward=wc.copy()
        value=0;mass=0;vmax=0
        # n ordinary arrivals and one inserted arrival, in arbitrary order.
        for n in range(13):
            reward=mx(reward[:,None,:],self.pmin,self.pmax)
            vmax=np.maximum(vmax,reward[:,-1])
            value+=vmax*count
            mass+=count
            count=count*t//(S*(n+1))
        value+=(S-mass)*wc.max(1)
        temp=up(value.sum(),2*S)
        W=div(root(div(temp,self.omega[1])),self.e)
        BB=div(root(div(vb[1:],self.omega[1:]).max()),2*self.e)
        vals.append([d,J,W,BB,chi])
    return np.array(vals)
  def verify(self):
    self.trap()
    return self.coefficients(self.assess())
  def coefficients(self,vals):
    _,J,W,Bp,chi=vals.T
    assert vals.min()>=0 and vals.max()<3*S
    # A numerical proposal, subsequently checked using only integers.
    def F(t):return np.cumsum(t)*self.dt/S
    w=np.ones(self.n)
    for _ in range(50):
        t=chi/S*w*w
        z=J/S*w+Bp/S*np.sqrt(F(t))+F((W/S*w)[::-1])[::-1]
        w=np.sqrt(z*z+F(t+z*z))
        w=w/w.max()
    w=np.rint(w*S).astype(np.int64)
    assert w.min()>0 and w.max()<=S
    def past(t):return mulup(np.cumsum(t),self.dt)
    def future(t):return past(t[::-1])[::-1]
    t=mulup(chi,mulup(w,w))
    z=mulup(J,w)+mulup(Bp,root(past(t)))+future(mulup(W,w))
    assert z.max()<4*S
    ratio=div(root(mulup(z,z)+past(mulup(z,z)+t)),w)
    self.rows=np.column_stack([vals,w,z,ratio])
    return int(ratio.max())

# Reference weights are uniform or proportional to exp[-(a-4)^2/8].
# Name, reference, lower/upper temperature, minimum endogenous share,
# maximum horizon, slab count, win-value radius, minimum weight parameter,
# and strict ceilings in thousandths (first, critical).
CASES=[
    ('tight','uniform',119,121,998,1005,56,50,950,(923,989)),
    ('tight','G0',115,125,990,1010,36,250,950,(965,938)),
    ('longer','G0',119,121,998,1100,40,50,950,(939,892)),
]
def run_case(item):
    case,rule,j=item
    name,anchor,emin,emax,endog,H,n,pert,omega,ceilings=case
    v=Proof(rule,anchor,emin,emax,endog,H,n,pert,omega)
    result=v.verify()
    assert result<ceilings[j]*10000<S
    rows=v.rows.tolist()
    ql,qu=v.box
    assert min(row[5] for row in rows)>0
    return dict(case=name,rule=rule,reference=anchor,emin=emin,emax=emax,
                eta_min=endog,H_min=H_MIN,H_max=H,win_radius_millionths=pert,
                weight=omega,initial_budget_ticks=B-1,any_signal=False,slabs=n,
                upper=result,slab_data=rows,lower_bid=ql.tolist(),upper_bid=qu.tolist())

if __name__=='__main__':
    import json,os
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    if not __debug__: raise RuntimeError('Assertions are required')
    queue=[(case,rule,j) for case in CASES for j,rule in enumerate(('first','second'))]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('SHARP_WORKERS','2'))) as pool:
        results=list(pool.map(run_case,queue))
    for x in results:
        print(x['case'],x['reference'],x['rule'],x['upper']/S)
    out=Path(__file__).resolve().parent/'results'
    out.mkdir(exist_ok=True)
    record=dict(scale=S,parameter_scale=1000,fields=['D','J','W','B','chi','weight_time','Z','ratio'],
                certificates=results)
    (out/'tight_budget_certificate.json').write_text(json.dumps(record,indent=2)+'\n')

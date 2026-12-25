"""Section 4.3, Table 2 and Section OA.4: uniqueness thresholds for hard scoring auctions with k rivals.
Exact rational arithmetic: a weight w = K^n 1 (a polynomial) certifies K w <= kappa w on [0,H]
when every Bernstein coefficient ratio is below kappa < 1 (Section OA.3.2 test)."""
from fractions import Fraction as Q
from math import comb
import json, sys
def add(*ps): return [sum((p[i] for p in ps if i<len(p)),Q(0)) for i in range(max(map(len,ps)))]
def scale(a,p): return [a*v for v in p]
def bern(p,n): return [sum(a*comb(i,j)/comb(n,j) for j,a in enumerate(p) if j<=i) for i in range(n+1)]
# spans valid for every Borel bid set in [0,0.20], every k, equal type shares (Proposition, design (5) with max rival bid)
SPANS={'first':dict(R=(Q('0.20'),Q('0.285')),P=Q('0.285'),G=(Q('0.20'),Q('0.355'))),
       'critical':dict(R=(Q('0.165'),Q('0.285')),P=Q('0.285'),G=(Q('0.33'),Q('0.45')))}
XI=(Q(1,2),Q(1,2))
def operator(H,e,sp,delta,xi=XI):
    R0,R1=sp['R']; Rs=max(R0,R1); cosc=Rs**2*(1+H)**2/(8*e)
    Om=(R0+cosc,R1+cosc); Ombar=xi[0]*Om[0]+xi[1]*Om[1]; Gbar=xi[0]*sp['G'][0]+xi[1]*sp['G'][1]
    def Lmul(c,b,v):   # pointwise (c + b*h(x))/(4e) * v, h = H(1-y)
        return add(scale((c+b*H)/(4*e),v),[Q(0)]+scale(-b*H/(4*e),v))
    def F(v): return [Q(0)]+[H*x/(i+1) for i,x in enumerate(v)]
    def K(w):
        A=Lmul(Gbar,2*Ombar,w); U=F(A)
        Y=add(A,[sum(U)],scale(-1,U),scale(2,Lmul(sp['P'],Om[0]+Om[1],F(w))))
        return scale(delta,add(Y,F(Y),F(w)))
    return K
def kappa_bound(H,e,sp,delta,n):
    K=operator(H,e,sp,delta); w=[Q(1)]
    for _ in range(n): w=K(w); w=scale(1/max(w),w)
    z=K(w); m=len(z)-1; a,b=bern(w,m),bern(z,m)
    assert min(a)>0
    return max(r/s for r,s in zip(b,a))
def threshold(H,rule,k,n=14,step=Q(1,200),lo=Q(1,100),hi=Q(500)):
    sp=SPANS[rule]; d=Q(k)
    passes=lambda e: kappa_bound(H,e,sp,d,n)<1
    # geometric search then grid bisection on multiples of step
    e=lo
    while not passes(e): e*=2
    hi_i=int(e/step)+1; lo_i=max(1,int(e/2/step))
    while hi_i-lo_i>1:
        mid=(lo_i+hi_i)//2
        if passes(mid*step): hi_i=mid
        else: lo_i=mid
    eps=hi_i*step
    return eps, kappa_bound(H,eps,sp,d,n)
if __name__=='__main__':
    from pathlib import Path
    root=Path(__file__).resolve().parent
    # check: the one-rival spans of Section OA.3.1 reproduce Proposition 1 at H=1
    sp1={'R':(Q('0.20'),Q('0.2675')),'P':Q('0.2675'),'G':(Q('0.20'),Q('0.32'))}
    k1=kappa_bound(Q(1),Q('0.6103'),sp1,Q(1),14); assert k1<1 and abs(float(k1)-0.9999923)<1e-6
    out=[]
    for H in (Q(1,2),Q(1)):
        for k in (1,2,3,5,10):
            row={'H':str(H),'k':k}
            for rule in ('first','critical'):
                eps,kap=threshold(H,rule,k)
                assert kap<1 and kappa_bound(H,eps-Q(1,200),SPANS[rule],Q(k),14)>=1
                row[rule]=str(eps); row[rule+'_kappa_upper']=float(kap)
            print(row, flush=True); out.append(row)
    shares=[]
    for xi in ((Q(3,4),Q(1,4)),(Q(1,4),Q(3,4))):
        operator.__defaults__=(xi,)
        for k in (1,2,3):
            row={'share_type1':str(xi[1]),'H':'1','k':k}
            for rule in ('first','critical'):
                eps,kap=threshold(Q(1),rule,k); row[rule]=str(eps)
            print(row, flush=True); shares.append(row)
    operator.__defaults__=(XI,)
    (root/'results').mkdir(exist_ok=True)
    json.dump({'equal_shares':out,'unequal_shares':shares},open(root/'results'/'krivals.json','w'),indent=1)

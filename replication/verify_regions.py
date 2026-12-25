"""Verify Bernstein coefficient inequalities for the sharp auction regions.
Every calculation up to the displayed, outward-rounded bounds uses fractions.
Run with Python 3 from the replication directory. No external dependencies.
"""
from fractions import Fraction as Q
from math import comb, factorial
from pathlib import Path
import json

def add(*a):
    return [sum((p[j] for p in a if len(p)>j),Q(0)) for j in range(max(map(len,a)))]

def mul(p,q):
    c=[Q(0)]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q): c[i+j]+=x*y
    return c

def F(p,H):
    """H times the integral from 0 to x. Polynomials in ascending powers."""
    return [Q(0)]+[H*v/(i+1) for i,v in enumerate(p)]

def U(p,H):
    """H times the integral from x to 1."""
    y=F(p,H)
    return [sum(y)]+[-v for v in y[1:]]

def bern(p,n):
    assert len(p)<=n+1
    return [sum(c*comb(i,j)/comb(n,j) for j,c in enumerate(p) if j<=i) for i in range(n+1)]

def up(x):
    return -(-1000*x.numerator//x.denominator)

def show(x):
    return f'{x//1000}.{x%1000:03d}'

def certificate(H,e,mechanism,w,case):
    H,e=Q(H),Q(e)
    w=[Q(c) for c in w]
    A,R={'first':(Q('0.26'),Q('0.23375')), 'critical':(Q('0.225'),Q('0.19375'))}[mechanism]
    T=P=Q('0.2675')
    scale=Q(1)
    if case=='perturbed':
        perturb=Q('.001')
        A+=4*perturb
        P+=4*perturb
        R+=2*perturb
        T+=2*perturb
    D=T*T*(1+H)**2/(8*e)
    if case=='Shannon':
        # The positive Taylor terms give exp(2.2)>9 and hence log 9<2.2.
        assert sum(Q('2.2')**i/factorial(i) for i in range(13))>9
        D=e*Q('2.2')
    if case=='concentrated':
        # exp(z) <= (1-z/n)^(-n) for z in [0,n).
        z=T*(1+H)/e
        assert z==Q(107,24) and (1-z/1000)**(-1000)<88
        theta=Q('.0003')
        scale=Q('.11')
        assert 4*88*theta/(1-theta)<scale
    O=R+D
    L=[(A+2*O*H)/(4*e),-2*O*H/(4*e)]
    B=[(P+2*O*H)/(4*e),-2*O*H/(4*e)]
    X=mul(L,w)
    Y=mul([scale],add(X,U(X,H),mul([Q(2)],mul(B,F(w,H)))))
    M=add(Y,F(Y,H),F(w,H))
    n=len(M)-1
    u=bern(w,n)
    assert min(u)>0
    v=bern(M,n)
    ratios=[m/x for m,x in zip(v,u)]
    caps=[up(z) for z in ratios]
    ceiling=max(caps)
    assert all(vv<=Q(ceiling,1000)*uu for vv,uu in zip(v,u))
    return dict(case=case,mechanism=mechanism,H_max=str(H),epsilon_min=str(e),
                A=str(A),R=str(R),P=str(P),T=str(T),D=str(D),scale=str(scale),
                weight_ascending=list(map(str,w)),degree=n,
                M_bernstein=list(map(str,v)),weight_bernstein=list(map(str,u)),
                exact_ratios=list(map(str,ratios)),
                upper_ratios=[show(c) for c in caps],K_upper=show(ceiling),
                certified=ceiling<1000)

def main():
    assert F([Q(1)],Q(1))==[0,1] and U([Q(1)],Q(1))==[1,-1]
    assert bern([Q(1),Q(2),Q(3)],2)==[1,2,6]
    assert mul([1,1],[1,-1])==[1,0,-1] and up(Q(1,3))==334
    rows=[]
    for case,H,e,w in [('KL','.15','.12',(1,1)),('KL','.18','.12',(1,1)),
                       ('KL','1','.65',(1,3,3)),('perturbed','.15','.12',(1,1)),
                       ('Shannon','.15','.12',(1,'.2')),('concentrated','1','.12',(1,1,2))]:
        for mech in ('first','critical'):
            row=certificate(H,e,mech,w,case)
            rows.append(row)
            print(case,H,e,mech,row['K_upper'],row['upper_ratios'])
    assert len(rows)==12 and all(row['certified'] for row in rows)
    out=Path('results/regions.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__': main()

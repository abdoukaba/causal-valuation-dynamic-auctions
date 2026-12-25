"""Proposition 1. Exact time-weight tests in Online Resource 2, Section 3.3.

Run with Python 3 (standard library) and assertions enabled. Inputs are
rational witnesses rather than rounded evaluations from an optimizer.
Polynomials are arrays of ascending monomial coefficients, including zeros.
"""
import json, csv
from pathlib import Path
from math import comb
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parent


def add(*polys):
    return [sum((p[i] for p in polys if i<len(p)),Q(0)) for i in range(max(map(len,polys)))]

def scale(a,p):
    return [a*v for v in p]

def bern(p,n):
    return [sum(a*comb(i,j)/comb(n,j) for j,a in enumerate(p) if j<=i) for i in range(n+1)]

def halves(b):
    """de Casteljau subdivision of Bernstein coefficients at the midpoint."""
    layers=[b]
    while len(layers[-1])>1:
        row=layers[-1]
        layers.append([(x+y)/2 for x,y in zip(row,row[1:])])
    return [r[0] for r in layers],[r[-1] for r in layers[::-1]]

def ok(b,depth=0):
    if min(b)>=0:return True
    if b[0]<0 or b[-1]<0 or depth>=20:return False
    return all(ok(bb,depth+1) for bb in halves(b))

def operator(H,e,rule):
    """Normalized KL, k=eta=m=1. The inner function computes K applied to w."""
    # Unit coordinate y = x/H with elapsed time x in [0,H].
    g,r={'first':(Q('.26'),Q('.23375')),'critical':(Q('.225'),Q('.19375'))}[rule]
    p=Q('.2675')
    b=2*H*(r+p**2*(1+H)**2/(8*e))
    def L(c,v):
        return add(scale((c+b)/(4*e),v),[Q(0)]+scale(-b/(4*e),v))
    def F(v):return [Q(0)]+[H*x/(i+1) for i,x in enumerate(v)]
    def K(w):
        A=L(g,w)
        U=F(A)
        Y=add(A,[sum(U)],scale(-1,U),scale(2,L(p,F(w))))
        return add(Y,F(Y),F(w))
    return K

def prove(w,K,k):
    assert 0<k<1 and min(bern(w,len(w)-1))>0
    d=add(scale(k,w),scale(-1,K(w)))
    return ok(bern(d,len(d)-1))

def bracket(H,eps,rule,n=14):
    K=operator(H,eps,rule)
    w=[Q(1)]
    for _ in range(n):w=K(w)
    z=K(w)
    m=len(z)-1
    a,b=bern(w,m),bern(z,m)
    assert min(a)>0
    t=[r/s for r,s in zip(b,a)]
    return min(t),max(t)

def dual_test(H,rule,epsilon,support):
    # At the preceding grid point, the positive weighted sum of
    # (K-I)y^j is strictly positive for j=0,...,3. This rejects all
    # polynomials with nonnegative monomial coefficients at once.
    K=operator(H,epsilon-Q('0.005'),rule)
    assert support and all(isinstance(i,int) and isinstance(a,int) and 0<=i<=1000 and a>0 for i,a in support)
    tests=[]
    for j in range(4):
        t=[Q(0)]*j+[Q(1)]
        d=add(K(t),scale(-1,t))
        value=sum(a*sum(c*Q(i,1000)**k for k,c in enumerate(d)) for i,a in support)
        assert value>0
        tests.append(value/sum(a for _,a in support))
    return min(tests)


def decimal(x,places):
    """Format finite decimals exactly. Reject precision loss."""
    v=Q(x)*10**places
    assert v.denominator==1 and v>=0
    z,r=divmod(v.numerator,10**places)
    return str(z)+'.'+str(r).zfill(places)

def down(x,places=9):
    return decimal(Q((x*10**places)//1,10**places),places)

def up(x,places=9):
    return decimal(Q(-((-x*10**places)//1),10**places),places)

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    data=json.loads((ROOT/'threshold_witnesses.json').read_text())
    horizons=['0.25','0.50','0.75','1.00','1.25','1.50','2.00']
    assert len(data)==2*len(horizons)
    rows=[]
    max_gap=Q(0)
    for i,rec in enumerate(data):
        rule=rec['rule']
        H=Q(rec['H'])
        assert H==Q(horizons[i//2]) and rule==['first','critical'][i%2]
        eps=Q(rec['eps'])
        w=list(map(Q,rec['weight']))
        k=Q(rec['kappa'])
        assert eps>Q('0.005') and (eps*200).denominator==1
        assert len(w)==4 and w[0]==1 and min(w)>=0
        # The upper and lower tests refer to the same fixed payoff spans.
        assert prove(w,operator(H,eps,rule),k)
        minimum=dual_test(H,rule,eps,rec['support'])
        l=Q(rec['lower_units'],10000)
        u=Q(rec['upper_units'],10000)
        assert 0<l<u<=eps and u-l==Q('0.0001')
        n=rec['n_lower']
        m=rec['n_upper']
        assert {n,m}<={14,22}
        a,_=bracket(H,l,rule,n)
        _,b=bracket(H,u,rule,m)
        assert a>1>b
        gap=eps/l-1
        assert gap<Q('0.0367')
        max_gap=max(max_gap,gap)
        rows.append([decimal(H,2),rule,decimal(eps,3),decimal(k,5),
                     *[decimal(v,3) for v in w[1:]],decimal(l,4),decimal(u,4),
                     n,m,down(a),up(b),down(minimum),up(gap*100,6)])
    output=ROOT/'results'/'theorem1_horizons.csv'
    output.parent.mkdir(exist_ok=True)
    with output.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['H','rule','epsilon_grid','kappa_upper','c1','c2','c3',
                      'all_weights_lower','all_weights_upper','power_lower',
                      'power_upper','lower_endpoint_min_ratio_at_least',
                      'upper_endpoint_max_ratio_at_most','dual_margin_at_least',
                      'relative_gap_percent_at_most'])
        out.writerows(rows)
    print('14 grid minima, 14 preceding-grid exclusions and 28 bracket endpoints verified.')
    print('The maximum relative gap is at most '+up(max_gap*100,6)+' percent.')
    print('Wrote',output.name)

if __name__=='__main__':
    main()

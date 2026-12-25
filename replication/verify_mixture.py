"""Hard-auction mixture certificate. Pure Python. All proof decisions use integers
or fractions. No sampled times, projected posteriors, or floating point tests."""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

N = 48
H = Q(102,100)
E, U = Q(11,100), Q(13,100)
ETA = MIX = Q(19,20)
ERR = Q(1,1000)
TYPES, BIDS, BUDGETS = range(2), range(9), range(17)
SCALE = 10**15
DEPTH = 24

@lru_cache(None)
def exp_bounds(x):
    """Enclose (1+x/n)^n <= exp(x) <= (1-x/n)^(-n) for n=2^DEPTH."""
    y = Q(x, 2**DEPTH)
    assert abs(y) < 1
    lo = ((1+y)*SCALE)//1
    hi = -((-SCALE/(1-y))//1)
    for _ in range(DEPTH):
        lo = (lo*lo)//SCALE
        hi = -((-hi*hi)//SCALE)
    return Q(lo,SCALE), Q(hi,SCALE)

def event_payoff(rule,s,a,r,m):
    if not a:
        return Q(0)
    margin = a+4*s-m-4*r
    win = 1 if not m or margin>0 else Q(1,2) if margin==0 else 0
    charge = a if rule=='first' else max(0,m+4*r-4*s) if m else 0
    if win: assert 0<=charge<=a
    return win*(Q(12+13*s,100)+Q(7*m,800)-Q(charge,40))

def menu(b):
    return range(min(b,8)+1)

def robust_mean(f):
    return sum(max(f(r,m) for m in BIDS) for r in TYPES)/2

def score_bounds(rule,ell):
    c = 4 if rule=='first' else 8
    raw = {(s,a,r,m):event_payoff(rule,s,a,r,m)
           for s,a,r,m in product(TYPES,BIDS,TYPES,BIDS)}
    g = {(s,a,r,m):(1-ell)*v+ell*raw[s,a,r,c] for (s,a,r,m),v in raw.items()}
    # Direct action spans. Keeping rival type fixed sharpens A.
    def span(t):
        return max(robust_mean(lambda r,m:t(i,r,m)-t(j,r,m))
                   for i,j in product(BIDS,repeat=2))
    R = sum(span(lambda a,r,m:g[s,a,r,m]) for s in TYPES)/2 + 2*ERR
    P = span(lambda a,r,m:g[1,a,r,m]-g[0,a,r,m]) + 4*ERR
    def change(s,i,j,r):
        row = [raw[s,i,r,m]-raw[s,j,r,m] for m in BIDS]
        return max(row)-min(row)
    A = sum(max(change(s,i,j,r) for i,j,r in product(BIDS,BIDS,TYPES))
            for s in TYPES)/2 + 4*ERR
    # Suffix bounds on one-event utility across all possible remaining budgets.
    top, bot = {}, {}
    for s,r,m in product(TYPES,TYPES,BIDS):
        for b in reversed(BUDGETS):
            v = g[s,min(b,c),r,m]
            w = (1-MIX)/len(menu(b))
            dx = [g[s,a,r,m]-v for a in menu(b)]
            above = v + max(0,E*w*sum(exp_bounds(d/E)[1]-1 for d in dx))
            below = v + min(0,w*sum(dx))
            top[s,r,m,b] = max(above,top.get((s,r,m,b+1),above))
            bot[s,r,m,b] = min(below,bot.get((s,r,m,b+1),below))
    def comparison(s,b,a,t):
        immediate = robust_mean(lambda r,m:g[s,a,r,m]-g[s,t,r,m])+2*ERR
        future = []
        for j in range(3):
            i, k = max(0,b-a-8*j), max(0,b-t-8*j)
            future.append(robust_mean(lambda r,m:top[s,r,m,i]-bot[s,r,m,k])+2*ERR)
        assert 0 <= future[0] <= future[1] <= future[2]
        return immediate,future[0],future[1]-future[0],future[2]-future[1]
    pairs = {}
    for b in BUDGETS:
        t = min(b,c)
        w = (1-MIX)/len(menu(b))
        pairs[b] = (w/(MIX+w), [
             ([comparison(s,b,a,t) for s in TYPES],
              [comparison(s,b,t,a) for s in TYPES])
             for a in menu(b) if a!=t])
    return R,P,A,pairs

def concentration(pairs,h,with_cost):
    # Tail sums for the second and third or later future decisions.
    z = exp_bounds(-h)[1]
    t1,t2 = h-1+z,h-2+(2+h)*z
    def upper(args):
        a,b,c,d = args
        v = a+h*b+t1*c+t2*d
        return v/(E if v>=0 else U)
    def entropy(x):
        lo,hi = exp_bounds(x)
        return 1+(x-1)*(hi if x>=1 else lo)
    by_budget, D = [], Q(0)
    for b,(ratio,comparisons) in pairs.items():
        odds = [Q(0),Q(0)]
        cost = Q(0)
        for forward,reverse in comparisons:
            y = [upper(v) for v in forward]
            for s in TYPES:
                odds[s] += ratio*exp_bounds(y[s])[1]
            if with_cost:
                cost += U*ratio*max(entropy(max(y)),entropy(-max(map(upper,reverse))))
        D = max(D,cost)
        z = max(odds)
        by_budget.append(4*z/(1+z))
    return (by_budget[16],max(by_budget[8:]),max(by_budget)),D

def ceil6(x):
    return f"{-((-x*10**6)//1):07d}"[:-6]+"."+f"{-((-x*10**6)//1):07d}"[-6:]

def floor6(x):
    return f"{((x*10**6)//1):07d}"[:-6]+"."+f"{((x*10**6)//1):07d}"[-6:]

def verify(rule):
    record = {}
    for ell,required in [(Q(0),Q(1,2)),(Q(1,2),Q(3,5)),(Q(3,5),Q(3,5))]:
        R,P,A,pairs = score_bounds(rule,ell)
        (m0,m1,m2),D = concentration(pairs,H,ell==Q(3,5))
        guaranteed = ETA*exp_bounds(-H)[0]*(1-m0/4+H*(1-m1/4))
        assert guaranteed > required
        record[str(ell)] = dict(m_upper=list(map(ceil6,(m0,m1,m2))),
                                encounter_lower=floor6(guaranteed))
    # Apply the positive operator to w_i=1+3i/N on all N half-open cells.
    x = [Q(i,N) for i in range(N)]
    weights = [1+3*i for i in x]
    direct, posterior, mismatch, L, B = [],[],[],[],[]
    for left in x:
        h = H*(1-left)
        if left:
            (m0,m1,m2),_ = concentration(pairs,h,False)
        z = H*(left+Q(1,N))
        u = exp_bounds(-z)[0]
        direct.append(m2-u*((m2-m0)+z*(m2-m1)))
        posterior.append(m2-u*(m2-m1))
        mismatch.append(1-u*(1-m1/4))
        L.append((A+2*h*(R+D))/(4*E))
        B.append((P+2*h*(R+D))/(4*E))
    def integrate(vector,i,past):
        return H*sum(vector[:i+1] if past else vector[i:])/N
    f = [integrate(weights,i,True) for i in range(N)]
    v = [k*w for k,w in zip(L,weights)]
    S = [direct[i]*(v[i]+integrate(v,i,False)) + 2*posterior[i]*B[i]*f[i]
         for i in range(N)]
    bound = [(S[i]+integrate(S,i,True)+mismatch[i]*f[i])/weights[i]
             for i in range(N)]
    assert max(bound) < (Q(938,1000) if rule=='first' else Q(922,1000))
    record.update(R=ceil6(R),P=ceil6(P),A=ceil6(A),D_upper=ceil6(D),
                  ratios_upper=list(map(ceil6,bound)),kappa_upper=ceil6(max(bound)))
    return record

if __name__ == '__main__':
    out = Path(__file__).resolve().parent/'results'
    out.mkdir(exist_ok=True)
    records = {rule:verify(rule) for rule in ('first','second')}
    encoded = json.dumps(records,indent=2)+'\n'
    print(encoded)
    (out/'mixture_certificate.json').write_text(encoded)

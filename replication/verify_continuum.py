"""Optional corollary for closed bid menus containing zero and target.
Pure rational arithmetic. Place alongside verify_mixture.py."""
from verify_mixture import Q, E, U, H, N, ERR, ETA, exp_bounds, ceil6, floor6
import json
from pathlib import Path

def data(rule,ell):
    if rule=='first':
        theta = Q('0.015')
        free = ('0.1475','0.2','0.2675','0.2675')
        at_c = ('0.05','0.06125','0.185','0.1575')
        A = Q('0.260')+4*ERR
    else:
        theta = Q('0.025')
        free = ('0.045','0.12','0.2675','0.2675')
        at_c = ('0.0025','0.0025','0.140','0.1425')
        A = Q('0.225')+4*ERR
    gamma,r0,r1,P = [(1-ell)*Q(x)+ell*Q(y)+k*ERR
                     for x,y,k in zip(free, at_c, (2,2,2,4))]
    d0 = theta*(r1+E*(exp_bounds(gamma/E)[1]-1))
    d1 = gamma+theta*r1 if rule=='first' else r1
    assert 0<d0<=d1<=r1 and r1>=r0
    delta = (d0,d1,r1,r1,r1)
    def mass(h):
        c = exp_bounds(-h)[1]
        m = []
        for j in range(3):
            f,g,k = delta[j:j+3]
            v = (gamma+h*f+(h-1+c)*(g-f)+(h-2+(2+h)*c)*(k-g))/E
            odds = theta*exp_bounds(v)[1]/(1-theta)
            m.append(4*odds/(1+odds))
        assert m[0]<=m[1]<=m[2]<=4
        return m
    y = (gamma+H*r1)/E
    assert y>=1
    D = U*theta*(1+exp_bounds(y)[1]*(y-1))/(1-theta)
    return A,P,(r0+r1)/2,D,mass

def verify(rule):
    steps = ['0','.5','.6']+(['.63'] if rule=='first' else [])
    out = {}
    for step,required in zip(steps, steps[1:]+[steps[-1]]):
        A,P,R,D,mass = data(rule,Q(step))
        m0,m1,m2 = mass(H)
        lower = ETA*exp_bounds(-H)[0]*(1-m0/4+H*(1-m1/4))
        out[step] = floor6(lower)
        assert lower>Q(required)
    w, alpha, beta, omega, L, B = [],[],[],[],[],[]
    for j in range(N):
        x = Q(j,N)
        w.append(1+Q(11 if rule=='first' else 9,4)*x)
        h = H*(1-x)
        m0,m1,m2 = mass(h)
        z = H*Q(j+1,N)
        i = exp_bounds(-z)[0]
        alpha.append(m2-i*((m2-m0)+z*(m2-m1)))
        beta.append(m2-i*(m2-m1))
        omega.append(1-i*(1-m1/4))
        L.append((A+2*h*(R+D))/(4*E))
        B.append((P+2*h*(R+D))/(4*E))
    def past(v,j):return H*sum(v[:j+1])/N
    def future(v,j):return H*sum(v[j:])/N
    v = [k*a for k,a in zip(L,w)]
    s = [alpha[j]*(v[j]+future(v,j))+2*beta[j]*B[j]*past(w,j) for j in range(N)]
    ratios = [(s[j]+past(s,j)+omega[j]*past(w,j))/w[j] for j in range(N)]
    assert max(ratios)<Q('0.988' if rule=='first' else '0.888')
    return dict(invariant_lower=out,kl_cost_upper=ceil6(D),kappa_upper=ceil6(max(ratios)),
                ratios_upper=list(map(ceil6,ratios)))

if __name__=='__main__':
    out = Path(__file__).resolve().parent/'results'
    out.mkdir(exist_ok=True)
    records = {rule:verify(rule) for rule in ('first','second')}
    encoded = json.dumps(records,indent=2)+'\n'
    print(encoded)
    (out/'continuum_certificate.json').write_text(encoded)

"""Brackets for the best m=1 weights in Table 2 at unit horizon and exposure."""
from verify_regions import Q, F, U, mul, add, bern
from pathlib import Path
import json

def test(rule,e,steps=14):
    gamma,average={'first':(Q('.26'),Q('.23375')),'critical':(Q('.225'),Q('.19375'))}[rule]
    r=Q('.2675')
    om=average+r*r/(2*e)
    L=[(gamma+2*om)/(4*e),-om/(2*e)]
    B=[(r+2*om)/(4*e),-om/(2*e)]
    def K(w):
        p=mul(L,w)
        y=add(p,U(p,1),mul([Q(2)],mul(B,F(w,1))))
        return add(y,F(y,1),F(w,1))
    w=[Q(1)]
    for _ in range(steps):w=K(w)
    z=K(w)
    n=len(z)-1
    a,b=bern(w,n),bern(z,n)
    assert min(a)>0
    ratios=[v/u for u,v in zip(a,b)]
    return min(ratios),max(ratios)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    out=[]
    for rule in ['first','critical']:
        l,h=5000,6500
        while h>l+1:
            m=(l+h)//2
            a,b=test(rule,Q(m,10000))
            if a>=1:l=m
            elif b<1:h=m
            else:raise ArithmeticError("Increase iterations before attempting narrower brackets")
        for i in [l,h]:
            a,b=test(rule,Q(i,10000))
            assert a>=1 if i==l else b<1
            floor=10**7*a.numerator//a.denominator
            ceil=-(-10**7*b.numerator//b.denominator)
            out.append(dict(rule=rule,epsilon=i,lower=floor,upper=ceil))
            print(rule,i/10000,floor/10**7,ceil/10**7,flush=True)
    (Path(__file__).parent/'results'/'thresholds.json').write_text(json.dumps({'epsilon_scale':10000,'ratio_scale':10**7,'steps':14,'bounds':out},indent=2)+'\n')

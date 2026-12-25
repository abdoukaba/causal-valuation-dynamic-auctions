"""Section OA.4: brute-force check of the general span bounds for the k-rival hard scoring design
D_s(v)=0.12+0.13 s+0.35 max_j m_j, score a+0.10 s, no reserve, uniform ties, abstainers excluded."""
import itertools
from fractions import Fraction as Fr
G=[Fr(i,40) for i in range(9)]           # 0..0.20 step 0.025
def outcome(s,a,prof,rule):
    """return (win prob, surplus if win) at own type s, bid a, rival profile [(r,m)]"""
    if a==0: return Fr(0),Fr(0)
    own=a+Fr(1,10)*s
    pos=[(r,m) for r,m in prof if m>0]
    sc=[m+Fr(1,10)*r for r,m in pos]
    M=max([m for r,m in prof],default=Fr(0))
    D=Fr(12,100)+Fr(13,100)*s+Fr(35,100)*M
    top=max(sc,default=None)
    if top is not None and top>own: return Fr(0),None
    ties=sum(1 for x in sc if x==own)
    p=Fr(1,1+ties)
    if rule=='F': c=a
    else: c=max(Fr(0),(top if top is not None else Fr(-10**9))-Fr(1,10)*s) if top is not None else Fr(0)
    return p,D-c
def stats(k,rule):
    Sp={0:None,1:None};Sm={0:None,1:None};Dl={0:Fr(0),1:Fr(0)};Pi=Fr(0)
    profs=list(itertools.product([(r,m) for r in (0,1) for m in G],repeat=k))
    for s in (0,1):
        for a in G[1:]:
            for prof in profs:
                p,y=outcome(s,a,prof,rule)
                if p>0:
                    Sp[s]=y if Sp[s] is None else max(Sp[s],y); Sm[s]=y if Sm[s] is None else min(Sm[s],y)
                    # change one rival's bid (same type)
                    for j in range(k):
                        r,m=prof[j]
                        for m2 in G:
                            pr2=list(prof); pr2[j]=(r,m2); p2,y2=outcome(s,a,pr2,rule)
                            if p2>0: Dl[s]=max(Dl[s],abs(y-y2))
                    if s==0:
                        p1,y1=outcome(1,a,prof,rule); assert p1>=p
                        Pi=max(Pi,y1-y)
    return Sp,Sm,Dl,Pi
for rule in ('F','C'):
    for k in (1,2):
        Sp,Sm,Dl,Pi=stats(k,rule)
        R={s:max(0,Sp[s])-min(0,Sm[s]) for s in (0,1)}
        P=max(Pi,Sp[1],0)-min(0,Sm[1])
        Gm={s:max(Dl[s],Sp[s],0)-min(-Dl[s],Sm[s],0) for s in (0,1)}
        f=lambda x: float(x)
        print(rule,k,'S+',f(Sp[0]),f(Sp[1]),'S-',f(Sm[0]),f(Sm[1]),'Delta',f(Dl[0]),f(Dl[1]),'Pi',f(Pi),'| R',f(R[0]),f(R[1]),'P',f(P),'Gamma',f(Gm[0]),f(Gm[1]))

# expected suprema on the grid are bounded by the continuum values used in the paper

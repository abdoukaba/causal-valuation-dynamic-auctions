"""Components of a bid's advantage (Proposition 3, Table 4) at the benchmark.

C(a) - C(0) = r(a) - B(a) + I(a), evaluated in the projected model at a decision in time cell j,
with V the continuation value at the start of cell j+1 (the value just after the decision).
I_W is the information term when only the win/loss indicator is observed (price withheld),
holding the same continuation function and posterior formula fixed.
"""
import json
import numpy as np
from bid_decomposition_solver import Market, NA, NB, NZ, TICK


def ip(mk, V, b, x):
    i, t = mk.interp(np.array([x]))
    return (1 - t[0]) * V[b, i[0]] + t[0] * V[b, i[0] + 1]


def decompose(mk, j, b, pidx):
    ell, R, EP, GR, u, i, t, C = mk.cache[j]
    V = mk.Vnext[j]
    p = mk.p[pidx]
    rows = []
    pol = mk.pol[j][b, pidx]
    for a in range(1, min(b, 8) + 1):
        r = (1 - p) * R[0, a] + p * R[1, a]
        uz = u[pidx, a]
        posts = np.where(uz > 0, p * ell[1, a] / np.where(uz > 0, uz, 1), 0)
        Bterm = Iterm = 0.0
        for z in range(NZ):
            if uz[z] <= 0:
                continue
            c = 0 if z == 0 else z - 1
            Bterm += uz[z] * (ip(mk, V, b, posts[z]) - ip(mk, V, b - c, posts[z]))
            Iterm += uz[z] * ip(mk, V, b, posts[z])
        Iterm -= V[b, pidx]
        # win-only coarsening
        uW = uz[1:].sum()
        pW = p * ell[1, a, 1:].sum() / uW if uW > 0 else 0.0
        IW = uz[0] * ip(mk, V, b, posts[0]) + uW * ip(mk, V, b, pW) - V[b, pidx]
        lhs = mk.eps * (np.log(pol[a] / pol[0]) - np.log(mk.rho[b, a] / mk.rho[b, 0]))
        rows.append(dict(bid=a * TICK, surplus=r, budget=-Bterm, info=Iterm, info_win_only=IW,
                         total=r - Bterm + Iterm, check=lhs - (r - Bterm + Iterm), prob=pol[a],
                         win=uW, Vdiff=V[b, pidx]))
    return rows, pol[0]


out = {}
for rule in ('first', 'critical'):
    mk = Market(rule)
    mk.solve()
    res = {}
    for label, j, b, pidx in [('entry', 0, 16, 20), ('mid_b8', 12, 8, 20)]:
        rows, p0 = decompose(mk, j, b, pidx)
        res[label] = dict(rows=rows, abstain_prob=p0)
        print(f'\n{rule} {label}: abstain prob {p0:.4f}')
        print(' bid   surplus   budget    info   infoW   total  prob   check')
        for d in rows:
            print(f"{d['bid']:.3f} {1e3*d['surplus']:8.3f} {1e3*d['budget']:8.3f} {1e3*d['info']:7.3f} "
                  f"{1e3*d['info_win_only']:7.3f} {1e3*d['total']:8.3f} {d['prob']:.4f} {d['check']:.1e}")
    out[rule] = res
json.dump(out, open('results/bid_decomposition.json', 'w'), indent=1, default=float)

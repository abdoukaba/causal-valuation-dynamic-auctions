"""Continuous-time uniqueness across private entry information structures.

Rebuild four interval certificates with verify_tiles.Proof. Run with --check
to verify the archived final inequalities in exact rational arithmetic with
the standard library. The resulting bounds concern the exact game. They do
not bound discretization error in causal_disclosure.py.
"""
from pathlib import Path
from fractions import Fraction as F
import json
import sys

FILE = Path(__file__).resolve().parent/'results'/'disclosure_certificate.json'
SCALE = 10_000_000
# Information, rule, temperature interval, minimum eta, slabs, box passes,
# and the reported upper bound in thousandths. Each upper eta and H is one.
KEYS = [
    ('calibrated', 'first', 118, 122, 995, 20, 7, 977),
    ('calibrated', 'second', 118, 122, 995, 20, 7, 952),
    ('disclosed', 'first', 115, 125, 900, 28, 8, 994),
    ('disclosed', 'second', 115, 125, 900, 28, 8, 796),
]


def enclose(key):
    from verify_tiles import Proof, S
    info, rule, lo, hi, eta, n, passes, cap = key
    assert S == SCALE
    # In Proof, signal=True removes both uses of the assumption that everyone
    # without a previous auction still has posterior 1/2. All posterior
    # enclosures then apply to [0,1] at every history, with or without a mark.
    p = Proof(rule, 'uniform', lo, hi, eta, 1000, n, 3200, 1000, True)
    p.trap(passes)
    assert (p.fresh == 0).all()
    if info == 'disclosed':
        # Only the final assessment exploits exact revelation. Conditional
        # on S, the known-type continuations are exact for the optimal plan.
        # Their incomplete-information loss is zero. Also dp/dtheta=0 on
        # reached histories, so the prior derivative term in Z vanishes.
        # Mark scores still enter the history law and the final F integral.
        # Retain conservative policy/budget boxes from the entire belief range.
        p.env = [(c, f, 0, 0*variance, lv, uv)
                 for c, f, loss, variance, lv, uv in p.env]
    vals = p.assess()
    if info == 'disclosed':
        vals[:, 3] = 0  # Effective coefficient of the posterior term.
    # All four eta ceilings are one, so no additional scaling is needed.
    upper = p.coefficients(vals)
    assert upper <= cap*(S//1000) < S
    return dict(key=list(key), upper=upper, box=[a.tolist() for a in p.box],
                slabs=p.rows.tolist())


def audit():
    data = json.loads(FILE.read_text())
    assert data['scale'] == SCALE and data['win_radius_millionths'] == 3200
    assert data['reference'] == 'uniform' and data['H_max'] == data['eta_max'] == 1
    assert len(data['certificates']) == len(KEYS)
    total = 0
    for key, cert in zip(KEYS, data['certificates']):
        info, rule, lo, hi, eta, n, passes, cap = key
        assert list(key) == cert['key']
        low, high = cert['box']
        assert len(low) == len(high) == 2
        for a,b in zip(low,high):
            assert len(a) == len(b) == 9 and sum(a) <= SCALE <= sum(b)
            assert all(0 < x <= y <= SCALE for x,y in zip(a,b))
        rows = [[F(x,SCALE) for x in line] for line in cert['slabs']]
        assert len(rows)==n and all(len(r)==8 and min(r)>=0 and r[5]>0 for r in rows)
        # Work with squares only, using the recorded upper Z also in the
        # history term. Both roots below are eliminated by nonnegative signs.
        exposure = [v*w for loss,j,v,b,c,w,z,r in rows]
        hist = prior = F(0)
        for i,(loss,j,v,b,c,w,z,r) in enumerate(rows):
            if info == 'disclosed':
                assert loss == b == 0
            prior += c*w*w/n
            slack = z-j*w-sum(exposure[i:])/n
            assert slack >= 0 and slack**2 >= b*b*prior
            hist += (z*z+c*w*w)/n
            assert (r*w)**2 >= z*z+hist and r < 1
        assert max(r[-1] for r in cert['slabs']) == cert['upper'] <= cap*(SCALE//1000)
        total += n
        print(info,rule,n,cert['upper']/SCALE,flush=True)
    print(total,'time intervals checked with rational arithmetic.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    if '--check' not in sys.argv:
        records = [enclose(k) for k in KEYS]
        result = dict(scale=SCALE, H_max=1, eta_max=1, win_radius_millionths=3200,
                      reference='uniform', certificates=records)
        FILE.write_text(json.dumps(result, indent=2)+'\n')
    audit()

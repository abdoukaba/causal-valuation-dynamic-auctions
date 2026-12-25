"""A worked evaluation of the extrapolation bound (Proposition 7) from
no adoption (s=0) to full adoption (r=1) under first price. The modulus kappa and the time
weight f come from the certified entry-information region (results/disclosure_certificate.json).
The total-variation distances between the informed and uninformed cohort flows are taken from
the projected game, so the result illustrates the order of magnitude of the bound; it is not an
enclosure of the continuous-time residual."""
import json, math
import numpy as np
from experiment import Model
S = 1e7
c = json.load(open('results/disclosure_certificate.json'))['certificates'][0]
assert c['key'][1] == 'first'
kappa = c['upper']/S
f = np.array([s[5] for s in c['slabs']])/S          # time weight on the 24 slabs of [0,1]
G, delta, H = 0.32, 1.0, 1.0
base = Model(mechanism='first'); disc = Model(mechanism='first', disclose=True)
q0, pi0, k0, s0 = base.solve(tol=1e-10)
fa, _ = base.forward(k0, pi0); fb, _ = disc.forward(k0, pi0)
tv = np.array([0.5*np.abs(np.array(b)-np.array(a)).sum() for a, b in zip(fa, fb)])
assert len(tv) == 24
f = f[np.minimum(((np.arange(24)+.5)/24*len(f)).astype(int), len(f)-1)]   # slab containing each cell midpoint
e = 2*(math.asin(1)-math.asin(0))*np.max(np.sqrt(tv)/f)
integral_c = np.mean(f/2)*H
bound = 2*G*(kappa+delta)/(1-kappa)*e*integral_c
print(f'kappa={kappa:.7f}  max TV={tv.max():.4f}  e<={e:.4f}  int c={integral_c:.4f}')
print(f'bound on |M(1)-M(0)-D(0)| = {bound:.4f}; the computed private gain is 0.00158 and the feedback is 0.00081')
json.dump(dict(kappa=kappa, tv_max=float(tv.max()), e=float(e), integral_c=float(integral_c), bound=float(bound)),
          open('results/pilot_bound_example.json', 'w'), indent=1)

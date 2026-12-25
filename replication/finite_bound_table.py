"""The analytical bound of Theorem 4 at the simulated market sizes,
next to the matched-market Monte Carlo gaps (results/matched_precision.csv)."""
import csv, math
from fractions import Fraction
from scipy.integrate import quad
G, k, eta, H, lam = 0.32, 1, 1.0, 1.0, 1.0
def gamma(N, j, t):
    z = math.expm1(eta*k*lam*t)
    return min(1.0, 3*j/(4*(N-1))*((j+k)*z*z + 2*(j-1)*z))
def Lam(N):
    f = lambda t: (1-eta)*gamma(N, 1, t) + eta*gamma(N, k+1, t)
    return lam*quad(f, 0, H/lam, limit=200, epsabs=1e-14)[0]
def Xi(N): return lam*quad(lambda t: gamma(N, 1, t), 0, H/lam, limit=200, epsabs=1e-14)[0]
assert abs(4*G*Lam(2048) - 0.003481) < 2e-6, 4*G*Lam(2048)
rows = list(csv.DictReader(open('results/matched_precision.csv')))
out = []
for r in rows:
    N = int(r['N']); b = 2*G*Lam(N)
    out.append(dict(rule=r['mechanism'], N=N, bound_payoff=b, gap=float(r['gap']), se=float(r['se']),
                    ratio_bound_to_se=b/float(r['se'])))
    print(f"{r['mechanism']:6s} N={N:5d}  Theorem-4 payoff bound {b:.6f}   simulated gap {float(r['gap']):+.6f} (s.e. {float(r['se']):.6f})   bound/s.e. {b/float(r['se']):5.1f}")
with open('results/finite_bound.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=out[0].keys()); w.writeheader(); w.writerows(out)

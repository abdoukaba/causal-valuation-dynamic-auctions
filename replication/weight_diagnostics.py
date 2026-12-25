"""Weight tails and effective sample size for sequential evaluation
(Proposition 7) when a deterministic target bid is logged with abstention probability alpha
at every opportunity and opportunities arrive as a Poisson process with mean H=1."""
import math, csv
H = 1.0
rows = []
for alpha in (0.05, 0.10, 0.25, 0.50):
    for j in (1, 2, 3, 4):
        reach = 1 - sum(math.exp(-H)*H**i/math.factorial(i) for i in range(j))
        ess = (1-alpha)**j                      # E[L]^2 / E[L^2] among campaigns reaching decision j
        rows.append(dict(alpha=alpha, decision=j, reach=reach, ess_share=ess, max_weight=(1-alpha)**-j,
                         abstention_weight=(1-alpha)**-(j-1)/alpha, effective_per_10000=1e4*reach*ess))
for r in rows:
    print(f"alpha={r['alpha']:.2f} j={r['decision']}  reach {r['reach']:.3f}  ESS share {r['ess_share']:.3f}  max L {r['max_weight']:.2f}  abstention weight {r['abstention_weight']:.1f}  effective/10k {r['effective_per_10000']:.0f}")
with open('results/weight_diagnostics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

"""Section 11 (Attributed and incremental value): conversion rates under eligibility and exclusion
in the Criteo evaluation split. Reads only aggregate files: results/counts.csv and results/diagnostics.json.
The ratio compares aggregate rates in the two randomized arms (delta method for the log ratio;
the arms are independent). It concerns eligibility, not ad exposure or auction wins."""
import csv, json, os, math
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
rows = {(r['sample'], r['arm']): r for r in csv.DictReader(open(os.path.join(R, 'counts.csv')))}
d = json.load(open(os.path.join(R, 'diagnostics.json')))
t, c = rows[('evaluation', '1')], rows[('evaluation', '0')]
y1, n1, y0, n0 = int(t['conversions']), int(t['n']), int(c['conversions']), int(c['n'])
r1, r0 = 1e5*y1/n1, 1e5*y0/n0
ratio = r0/r1
se_log = math.sqrt((1-y1/n1)/y1 + (1-y0/n0)/y0)
lo, hi = ratio*math.exp(-1.96*se_log), ratio*math.exp(1.96*se_log)
a = d['all_assign']['aipw']
print(f'eligible arm: {r1:.1f} per 100,000 ({y1} of {n1});  excluded arm: {r0:.1f} ({y0} of {n0})')
print(f'raw difference {r1-r0:.1f}; covariate-adjusted (AIPW) difference {a["mean"]:.1f} [{a["lo"]:.1f}, {a["hi"]:.1f}]')
print(f'excluded rate / eligible rate = {ratio:.3f} [{lo:.3f}, {hi:.3f}]  (incremental share {1-ratio:.3f} [{1-hi:.3f}, {1-lo:.3f}])')
print(f'eligible rate / incremental (raw) = {r1/(r1-r0):.2f}; with the AIPW difference = {r1/a["mean"]:.2f}')
print(f'estimated propensities range from {d["pmin"]:.3f} to {d["pmax"]:.3f} across pooled tests')
assert abs(r1-312.0) < .05 and abs(r0-194.9) < .05 and abs(ratio-0.6248) < 5e-4

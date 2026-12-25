"""Certified factor and slack for every stored certificate, and one
representative slab traced from the coefficients to the final ratio.
Reads results/sharp_certificate.json and results/tiles.json (integers in units of 1e-7)."""
import json, csv
S = 10_000_000
rows = []
for fname in ('sharp_certificate.json', 'tiles.json'):
    d = json.load(open(f'results/{fname}'))
    for c in d['certificates']:
        up = c['upper']
        if 'slab_data' in c:
            slabs = c['slab_data']; rule, ref = c['rule'], c['reference']
            emin, emax, Hm, etamin, etamax = c['emin'], c['emax'], c['H_max'], c['eta_min'], 1000
        else:
            slabs = c['slabs']; rule, ref, emin, emax, Hm, etamin, etamax = c['key'][:7]
        worst = max(s[-1] for s in slabs)
        assert worst <= up < S
        rows.append(dict(source=fname, case=c['case'], rule=rule, reference=ref,
                         eps_min=emin/1000, eps_max=emax/1000, eta_min=etamin/1000, eta_max=etamax/1000,
                         H_max=Hm/1000, slabs=len(slabs), certified_factor=up/S, slack=1-up/S))
with open('results/certificate_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for src in ('sharp_certificate.json', 'tiles.json'):
    for rule in ('first', 'second'):
        r = [x for x in rows if x['source'] == src and x['rule'] == rule]
        if r:
            print(f"{src:24s} {rule:6s} certificates {len(r):3d}  worst factor {max(x['certified_factor'] for x in r):.7f}  min slack {min(x['slack'] for x in r):.7f}  median factor {sorted(x['certified_factor'] for x in r)[len(r)//2]:.7f}")
c = json.load(open('results/sharp_certificate.json'))['certificates'][0]
print('representative slab (first price, point case, eps=0.12):', c['case'], c['rule'])
print(' fields', json.load(open('results/sharp_certificate.json'))['fields'])
for k in (0, len(c['slab_data'])//2, len(c['slab_data'])-1):
    print(' slab', k, [round(v/S, 7) for v in c['slab_data'][k]])

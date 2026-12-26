"""Role of the Gram-matrix bound in the first-price tile certificates.

Recomputes every first-price tile of tiles.csv twice: with the Gram-matrix bound on the
pooled information coefficient (as in verify_tiles.py) and with the cruder bound used for
critical price, which deducts only abstention. Writes results/gram_role.csv.
"""
import csv
from pathlib import Path
import verify_tiles as V

S = V.S
base = Path(__file__).resolve().parent

def crude(self):
    return S - self.box[0][:, 0].sum() // 2

def factor(key, use_gram):
    rule, anchor, low, hi, H, emin, emax, n, radius, steps = key
    p = V.Proof(rule, anchor, low, hi, emin, H, n, radius, 1000, False)
    p.trap(steps)
    if not use_gram:
        p.gram = crude.__get__(p)
    vals = p.assess()
    vals[:, [1, 2, 4]] = V.up(vals[:, [1, 2, 4]] * emax, 1000)
    return p.coefficients(vals) / S

if __name__ == "__main__":
    with (base / 'tiles.csv').open() as f:
        rows = list(csv.reader(f))[1:]
    out = []
    for r in rows:
        if r[1] != 'first':
            continue
        key = r[1:3] + list(map(int, r[3:]))
        g, c = factor(key, True), factor(key, False)
        out.append([r[0]] + key + [f"{g:.7f}", f"{c:.7f}", int(c < 1)])
        print(r[0], round(g, 6), round(c, 6), flush=True)
    with (base / 'results' / 'gram_role.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'rule', 'anchor', 'low', 'hi', 'H', 'emin', 'emax', 'n', 'radius', 'steps',
                    'factor_gram', 'factor_without_gram', 'passes_without_gram'])
        w.writerows(out)
    print(f"{sum(1 - o[-1] for o in out)} of {len(out)} first-price tiles fail without the Gram bound.")

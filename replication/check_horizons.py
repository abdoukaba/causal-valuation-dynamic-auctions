"""Check projected longer-horizon experiments against budgets.py and grid refinements."""
from pathlib import Path
import csv
from itertools import product
from math import exp

RESULTS = Path(__file__).resolve().parent / "results"
with (RESULTS / "dynamic_horizons.csv").open() as f:
    rows = [{k: (v if k == "mechanism" else float(v)) for k,v in row.items()}
            for row in csv.DictReader(f)]
with (RESULTS / "budgets.csv").open() as f:
    old = {(r["mechanism"],float(r["initial_budget"])):r for r in csv.DictReader(f)}
index = {(r["cells_per_unit"], r["belief_nodes"], r["mechanism"], r["initial_budget"], r["H"]):r
         for r in rows}
assert len(rows) == len(index) == 36
cases = list(product(("first", "second"), (.2,.4), (1,3,5)))
for row in rows:
    assert abs(max(row[f"target_{j}_profit"] for j in range(9)) - row["best_target_profit"]) < 1e-10
    assert abs(row["monetary_br"] - row["best_target_profit"] - row["adaptive_gain"]) < 1e-10
    assert abs(row["adaptive_gain"]/row["monetary_br"] - row["relative_gain"]) < 1e-10
    assert abs(row["opportunities"]/row["H"] - row["cells_per_unit"] *
               (1.-exp(-1./row["cells_per_unit"]))) < 1e-10
    assert 0. <= row["exhausted_share"] <= row["restricted_share"] <= 1.
    assert row["residual"] < 2e-8
    if row["H"]==1 and row["cells_per_unit"]==24:
        other = old[row["mechanism"],row["initial_budget"]]
        for x,y in (("population_profit","profit"), ("monetary_br","monetary_br"),
                    ("best_target_profit","best_commitment"), ("best_target","best_target")):
            assert abs(float(other[y])-row[x]) < 1e-10, (row,x,y)
print("All row checks passed. Largest undamped response residual =", max(r["residual"] for r in rows))
for x,y in [((24,41),(48,41)),((48,41),(48,81)),((24,41),(48,81))]:
    print(x,"->",y)
    for field in ("population_profit","relative_gain","restricted_share","best_target","adaptive_gain"):
        delta = [abs(index[x+c][field]-index[y+c][field]) for c in cases]
        print(field, "max absolute change", max(delta))
for c in cases:
    r = index[(48,81)+c]
    print(c[0],*(f"{r[x]:.6g}" for x in ["initial_budget","H","restricted_share",
          "exhausted_share","population_profit","best_target","best_target_profit","monetary_br",
          "adaptive_gain","relative_gain"]))

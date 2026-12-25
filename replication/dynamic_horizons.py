"""Projected value of a dynamic monetary response over a clipped fixed target.

Run in the replication directory with experiment.py. Time cells grow with H,
so the expected arrivals per cell remain constant across campaign lengths.
All deviations face the same fixed regularized population flow within a row.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import csv
import os

import numpy as np
from experiment import Model

RESULTS = Path(__file__).resolve().parent / "results"


def budget_exposure(m, kernels, policies):
    """Fraction of expected opportunities at which the full menu is unavailable."""
    dist = m.initial.copy()
    fraction = depleted = 0.0
    for (_, _, k), pi in zip(kernels, policies):
        fraction += dist[:m.A].sum() / m.M
        depleted += dist[0].sum() / m.M
        after = np.zeros_like(dist)
        for a, marks in enumerate(k):
            chosen = dist[a:] * pi[a:, :, a]
            for cost, K, _ in marks:
                after[a-cost:m.B+1-cost] += (K.T @ chosen.T).T
        dist = (1-m.arr) * dist + m.arr * after
        assert abs(dist.sum()-1) < 1e-10
    mean_budget = np.sum(dist * np.arange(m.B+1)[:, None] * m.h)
    assert 0 <= depleted <= fraction <= 1
    return fraction, depleted, mean_budget


def evaluate(case):
    mechanism, initial_budget, horizon, cells_per_unit, beliefs = case
    model = Model(mechanism=mechanism, A=8, P=beliefs, M=horizon*cells_per_unit,
                  H=horizon, eps=.12, regularizer="uniform")
    model.initial.fill(0.)
    model.initial[round(initial_budget / model.h), beliefs//2] = 1.
    _, policies, kernels, stats = model.solve()
    restricted, empty, budget = budget_exposure(model, kernels, policies)
    assert abs(budget + stats["spend"] - initial_budget) < 1e-10
    assert stats["residual"] < 2e-8
    target_profits = []
    for j in range(model.A+1):
        choice = np.minimum(np.arange(model.B+1), j)
        target = np.tile(np.eye(model.A+1)[choice, None, :], (1, model.P, 1))
        _, earnings = model.forward(kernels, [target]*model.M)
        assert abs(earnings["spend"] + earnings["mean_budget"] - initial_budget) < 1e-10
        target_profits.append(earnings["profit"])
    best = int(np.argmax(target_profits))
    full = stats["monetary_br"]
    gap = full-target_profits[best]
    assert full > 0 and gap >= -1e-10
    return dict(mechanism=mechanism, initial_budget=initial_budget, H=horizon,
                cells_per_unit=cells_per_unit, time_cells=model.M, belief_nodes=beliefs,
                opportunities=model.M * model.arr, eta=1., epsilon=model.eps,
                restricted_share=restricted, exhausted_share=empty,
                population_profit=stats["profit"], population_spend=stats["spend"],
                best_target=model.bids[best], best_target_profit=target_profits[best],
                monetary_br=full, adaptive_gain=gap, relative_gain=gap/full,
                residual=stats["residual"], iterations=stats["iterations"],
                **{f"target_{j}_profit": value for j, value in enumerate(target_profits)})


def main():
    jobs = [(m, b, h, k, p)
            for k, p in ((24, 41), (48, 41), (48, 81))
            for m, b, h in product(("first", "second"), (.2, .4), (1, 3, 5))]
    with ProcessPoolExecutor(max_workers=int(os.getenv("DYNAMIC_WORKERS", "2"))) as pool:
        rows = []
        for row in pool.map(evaluate, jobs):
            print(" ".join(f"{key}={row[key]:.6g}" if isinstance(row[key], float)
                           else f"{key}={row[key]}" for key in list(row)[:18]), flush=True)
            rows.append(row)
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "dynamic_horizons.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

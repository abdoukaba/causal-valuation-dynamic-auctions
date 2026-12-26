# Replication package

**Causal Valuation and Equilibrium Uniqueness in Dynamic Advertising Auctions**

Code archive for the manuscript submitted to the *Journal of Economic Dynamics and Control* (DOI: [10.5281/zenodo.25638102](https://doi.org/10.5281/zenodo.25638102)). Author: Abdou Kaba (University of San Francisco).

This archive contains all code, aggregate inputs, simulation and certificate outputs, and instructions needed to reproduce every table and figure in the paper and its Online Appendix (Online Resources 1A and 1B; Sections OA.1–OA.9 and OA.10–OA.17). No individual advertising records or fitted per-user predictions are included. `docs/Technical_Report.pdf` is an earlier technical report kept for reference; the paper does not cite it.

## Map from the paper to the code

| Paper | Content | Source |
|---|---|---|
| Section 4, Table 1, Proposition 1 | General regions and time-weight thresholds | replication/verify_regions.py, verify_thresholds.py, verify_theorem1_horizons.py |
| Section 4.3, Proposition 2, Table 2, Section OA.4 | Spans and uniqueness thresholds with many rivals | replication/verify_krivals.py, check_krivals_spans.py |
| Section 5, Table 3, Figure 1, Corollaries 4–6 | Certified first-price and critical-price regions | replication/verify_sharp.py, verify_tiles.py, verify_budget.py, check_*.py |
| Section 5 (continuous bids), Sections OA.3.4–OA.3.5 | Concentrated-reference and continuous-bid certificates | replication/verify_mixture.py, verify_continuum.py |
| Section 8, Table 4 | Projected profits, best responses and seller revenue | replication/experiment.py, seller_revenue.py, results/ |
| Section 8, Table 5 | Components of a bid's advantage (Proposition 4) | replication/bid_decomposition.py, bid_decomposition_solver.py |
| Section 9, Tables 8 and 9 | Private and market-wide disclosure; randomized bidding | replication/causal_disclosure.py, causal_market.py, check_causal.py |
| Section 10, Figure 2, Table 10 | Adoption path, commitment and adaptation | evidence/source/saturation.py, replication/entry_values.py |
| Section 11, Table 11, Figure OA.2, Section OA.16.1 | Criteo eligibility analysis | evidence/ (see evidence/README.md) |
| Section 11 (one sentence; the reweighting is not reported) | Reweighted JD.com coefficients | evidence/source/jd_inputs.csv, evidence/results/rival.csv |
| Section 11 (attributed and incremental value) | Criteo credited vs incremental conversions | evidence/source/attribution.py |
| Section 11.1, Table 12, Section OA.17 | AuctionNet audience-signal rollout, commitment and payment rule | auctionnet/ (see auctionnet/README.md) |

## Refinement, robustness and audit computations

| Paper | Content | Program |
|---|---|---|
| Section 8.1, Table 6, Section OA.11, Table OA.5 | Pilot and rollout contrasts under grid refinement and 14 alternative designs; bidder profit, seller receipts, total surplus | replication/refine_offsets.py (`refine`, `robust`) → results/grid_refinement.csv, robustness.csv |
| Section 6, Table OA.7 | Theorem 4 payoff bound at the simulated market sizes | replication/finite_bound_table.py → results/finite_bound.csv |
| Section 9.2, Table OA.10 | Weight tails and effective sample size for sequential evaluation | replication/weight_diagnostics.py → results/weight_diagnostics.csv |
| Section 10.2 | Numerical evaluation of the extrapolation bound (illustrative, not an enclosure) | replication/pilot_bound_example.py → results/pilot_bound_example.json |
| Section OA.7.3, Tables OA.3–OA.4 | Certified factor and slack for every stored certificate; traced slab | replication/certificate_summary.py → results/certificate_summary.csv |
| Section 5, after Lemma 2 | First-price tiles recomputed without the Gram-matrix bound (26 of 40 fail) | replication/check_gram_role.py → results/gram_role.csv |
| Section 11 | Conversion rates under eligibility and exclusion with a joint interval | evidence/source/attribution.py |
| Section 11.1, Table OA.14 | AuctionNet episode-level contrasts and leave-one-episode-out offsets | auctionnet/episodes.py → auctionnet/results/episodes.json |

## Bid decomposition (Table 5)

`bid_decomposition_solver.py` is a compact, independent implementation of the projected benchmark (nine bids, 17 budgets, 41 belief nodes, 24 time cells). It reproduces the hidden-regime rows of Table 4 and the disclosure profits of Table 6 to every reported digit. `bid_decomposition.py` evaluates the three components of Proposition 3 at entry and at the campaign midpoint and writes `results/bid_decomposition.json`. Both run in a few seconds with NumPy:

    cd replication
    python bid_decomposition_solver.py
    python bid_decomposition.py

## Quick audit

Use a fresh copy. Python 3.12.16 and the versions in requirements.txt were used. Do not disable assertions. Run from this directory.

    python -m pip install -r requirements.txt
    python check_all.py

The audit compares the estimates in the two numerical exercises, checks the decomposition on both grids, checks the quota and cutoff recursions, audits archived certificate inequalities and compares finite-market contrasts. A rerun may refresh generated aggregate CSV files. It does not refit the user models, repeat every simulation, independently prove interval enclosures or establish field validity. To verify the original archive hashes, run the following command before a rerun.

    sha256sum -c SHA256SUMS

## Results by location

| Paper | Design and units | Source |
|---|---|---|
| Section 11, Table 11, Figure OA.2 | Criteo conversion estimates per 100,000 arrivals under constructed quotas | evidence/results, especially contrasts.csv, family.csv, orders.csv and selection.csv |
| Section 11 (not reported in the current version) | Reweighted JD.com visits per 1,000 users | evidence/source/jd_inputs.csv and evidence/results/rival.csv |
| Sections 4 and 5, Tables 1–3, Figure 1 | Exact-clock uniqueness and verification of parameter intervals | replication/verify_*.py and replication/check_*.py |
| Sections 8 and 9, Tables 4, 8 and 9; Section OA.12 | Model profits, receipts and matched auction simulations | replication/results, replication/NUMERICS.md |
| Section 10, Figure 2 | Hidden and informed cohorts and total changes at eight adoption probabilities | evidence/source/saturation.py and evidence/results/saturation.csv |
| Section 10.3, Table 10 | Performance of optimized targets and adaptive rules, model profit units | replication/entry_values.py and replication/results/entry_values.csv |

For a complete rebuild of the record-level Criteo analysis, read evidence/README.md. It explains the data source, checksum and private cache. The original Criteo uplift data are subject to the provider's distribution terms. Eligibility was randomized by Criteo. The order and quotas were imposed by the researcher. JD.com microdata were not used. Neither study calibrates the adoption model.

The optional visit-based sensitivity exercise in the earlier technical report (docs/Technical_Report.pdf, Part A, Section 14) uses separate archived Criteo visit statistics and iPinYou counts. It does not supply conversion estimates for Section 2. See replication/transport_inputs/README.md.

## Rebuild partial adoption and the entry decomposition without user records

Run these commands from this directory. They replace the corresponding tabulations and redraw the empirical and adoption figures from the aggregate results. The solver in evidence/source/experiment.py is the model class extracted from replication/experiment.py. The independent computation against the original hidden flow is in replication/entry_values.py. The pilot and endpoint identities are checked across implementations by check_all.py.

    export OPENBLAS_NUM_THREADS=1
    (cd evidence && python source/saturation.py && python source/charts.py)
    (cd replication && python entry_values.py)
    python check_all.py

## Inspect the results

Open Gibbs_Auction_Explorer.html in a modern browser. It works offline and does not collect data. An online copy is at https://abdoukaba.github.io/causal-valuation-dynamic-auctions/Gibbs_Auction_Explorer.html. Eight scenarios show the projected response for a campaign at the selected time, budget and posterior, conditional on the stored rival flow. The explorer uses the 0.40 budget design. Changing the state queries one policy. It leaves the entire rival flow fixed. A second panel shows the pilot and rollout contrasts of Table 6 and Table OA.5 for all 16 designs, read from results/grid_refinement.csv and results/robustness.csv.

The commands in the auction sections below run from the replication directory. The programs use Python 3.12 with the versions in requirements.txt. Use a virtual environment and keep Python assertions enabled. The full numerical runs require NumPy, SciPy and Matplotlib. The short Decimal and Fraction audits use only the Python standard library. Read NUMERICS.md for design and output details. No microdata or live service is required.

## Causal results in Section 9

Start in the replication directory. These commands use the archived results, without a compiler or raw advertising files.

    python verify_disclosure.py --check
    python causal_disclosure.py --check
    python causal_market.py --summaries-only
    python check_causal.py
    python entry_values.py --check

The first command audits 96 time intervals for four certificates covering entry information. The second checks both disclosure decompositions on the two grids. The third rebuilds the randomized estimates from 4,096 independent block summaries. The fourth independently checks the estimates and the conditional bid and profit intervals with standard-library fractions. The fifth checks the commitment and adaptation decomposition against the pilot and market outcomes.

To rebuild the new results from their underlying inputs, run the following commands after the main equilibrium experiment. For a fresh replication of the full suite, rebuild the projected experiments described below before this step.

    export OPENBLAS_NUM_THREADS=1
    python verify_disclosure.py
    python causal_disclosure.py
    python entry_values.py
    python causal_market.py
    python empirical_transport.py
    python transport_bounds.py
    python check_causal.py

The full matched-market simulation runs 33,554,432 markets. It compiles causal_pairs.cpp in a temporary directory and needs a C++17 compiler available as c++ or through CXX. The other scripts require no C++ compiler. Keep assertions enabled. Fixed seeds make the block results reproducible in the tested environment. Floating-point libraries can differ slightly across systems.

The synthetic market supplies Tables 4, 6 and 8–10 in the paper. The exercise in the earlier technical report (docs/Technical_Report.pdf, Part A, Section 14) starts with archived Criteo moment summaries and iPinYou counts. It makes explicit assumptions linking the sources. See transport_inputs/README.md for provenance, limitations and the optional record-level reconstruction. No individual records are distributed. The supplementary calculations are independent of the synthetic disclosure experiment.

## Verify Proposition 1

    python verify_theorem1_horizons.py

This short verification uses only the Python standard library. The program reads threshold_witnesses.json and reconstructs Table OA.2 (Section OA.3.3 of the Online Appendix), for both mechanisms at seven horizons. It checks the passing weights, excludes every lower grid point within the stated polynomial class, and bounds the threshold for all admissible time weights to width 0.0001. The output is results/theorem1_horizons.csv. The paper uses Figure OA.1 for the fixed-score Gibbs illustration, Figure 1 for the certified regions and Figure 2 for adoption. Figure OA.2 shows the quota comparisons, and Figure 1 of the earlier technical report (docs/Technical_Report.pdf, Part A) shows the market simulations.

## Check the archived results

    python check_tiles.py
    python check_ratios.py
    python check_budget_ratios.py
    python check_horizons.py
    python report.py
    python plot_tiles.py

The first command audits 70 boxes and all 1,840 time intervals for the new pooled bounds. It also checks that the parameter intervals match without gaps and exports results/coverage.csv. The next two programs audit 264 time intervals over 11 comparisons for the first six rows of Table 3 and 264 intervals over six tests at the smaller budget. The Decimal checks use 60-digit arithmetic on archived upper bounds. The separate program check_horizons.py covers 36 numerical policy solves at longer horizons. The final commands check numerical identities and regenerate figures/numerics.pdf (docs/Technical_Report.pdf, Part A, Figure 1) and figures/coverage.pdf (Figure 1).

## Rebuild the analytical bounds

    export OPENBLAS_NUM_THREADS=1
    python verify_regions.py
    python verify_thresholds.py
    python verify_theorem1_horizons.py
    python verify_sharp.py
    python check_ratios.py
    python verify_tiles.py
    python check_tiles.py
    python plot_tiles.py
    python verify_budget.py
    python check_budget_ratios.py
    python verify_mixture.py
    python verify_continuum.py

The first program covers Table 1. The second independently recovers the unit-horizon thresholds from exact polynomial iteration. The third reproduces the seven-horizon comparison described above. The next five reconstruct Table 3 and Figure 1. The smaller-budget calculation is separate, as are the concentrated-reference comparisons. The verifier may search numerically for a time weight. Acceptance uses the interval comparison at that weight. Set TILE_WORKERS for parallel reconstruction of the new boxes. Its default is two. The complete reconstruction takes materially longer than the archived checks.

The default SHARP_WORKERS value is 2. Run python check_integer_ranges.py first second and python check_budget_ranges.py first second for additional diagnostics on signed-integer operations. The diagnostics instrument selected arithmetic expressions and supplement the analytical bounds on intermediate quantities.

## Reproduce the projected experiments

    export OPENBLAS_NUM_THREADS=1
    python experiment.py
    python extra_experiments.py
    python comparisons.py
    python budgets.py
    python dynamic_horizons.py
    python check_horizons.py
    python certificate_examples.py
    python information.py
    python anchor_performance.py
    python refine_anchor.py
    python seller_revenue.py
    python finite_precision.py
    python poisson_projection.py
    python report.py
    python build_explorer.py

The precision run generates 24,576 independent markets and 16,384,000 independent reference trajectories. To reuse the archived market and block data, run python finite_precision.py --summaries-only. Archived pilot files are retained but not reported. The longer-campaign solver uses two processes by default. Set DYNAMIC_WORKERS to change this. The output files are under results and figures. The last command builds a new explorer in the replication directory. Reruns can replace generated files, so retain a copy of the archive for comparison. Numerical rounding can vary across platforms.

For an optional JavaScript audit, use Node.js 18 or later from the replication directory.

    node check_explorer.cjs ../Gibbs_Auction_Explorer.html

This checks bid probabilities, feasibility, mark probabilities, mean posterior preservation and the two entry win probabilities at 133,824 grid states across eight scenarios, and that every stored offset equals one minus the ratio of rollout to pilot profit gain.

SHA256SUMS lists every distributed file. The longer-horizon experiments, residuals of the projected map and simulated finite markets are numerical results. The exact-clock uniqueness proof is separate.

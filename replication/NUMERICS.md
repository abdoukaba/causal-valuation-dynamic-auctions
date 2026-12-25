# Numerical replication

These programs use the synthetic two-bidder scoring game with uniform tie-breaking, no binding reserve, bid cap 0.2, score shift 0.10 for type 1, hidden prior one half, value 0.12 + 0.13s + 0.35m and no private diffusion. Monetary outcomes are normalized. The projected solver uses time cells with at most one arrival, linear posterior projection, exact tick payments and equally damped response iteration. The simulations use Poisson event counts and interpolate the projected action probabilities at an unprojected posterior.

## Commands

In the directory containing these programs, use Python 3 with numpy, scipy and matplotlib. The checked versions appear in results/numerical_checks.txt. No downloads or external data are required for an installed environment. Keep the listed order because comparisons.py reads the additional 33-bid results.

    export OPENBLAS_NUM_THREADS=1
    python experiment.py
    python extra_experiments.py
    python comparisons.py
    python budgets.py
    python certificate_examples.py
    python seller_revenue.py
    python finite_precision.py
    python poisson_projection.py
    python report.py

Run report.py alone to verify the archived numerical diagnostics and recreate figures/numerics.pdf. The separate analytical certificate checks are independent of these programs.

## Outputs

- results/equilibrium.csv, results/starts.jsonl: joint refinement path, disclosure and alternative initial flow checks.
- results/finite.csv, results/finite_replications.csv: Pilot with 30 matched-population replications per row, sample standard errors and individual replication summaries. Seed 20261214 is reset for each design. This allows common random numbers across designs. Replications within each design consume successive draws from the generator.
- results/certified_examples.json and results/bid_refinement.json: two short-horizon illustrations under strong regularization and two additional 33-bid cases.
- results/certificate_examples.csv: baseline grid calculations at H = 0.15 and ε = 0.12 for all three regularizers, and at H = 1 and ε = 0.65 for uniform KL, with both price rules.
- results/regularizers.csv: uniform KL, anchored KL and unnormalized Shannon, with separately solved conjectures. All choices include abstention. The anchor uses exp[-(a−0.10)^2/(2·0.05²)] normalized over affordable ticks. Monetary ratios compare each policy to the monetary BR against its own fixed flow. Regularized objective values have different normalizations.
- results/refinement.csv: isolated sensitivity to tick, posterior nodes and time cells. Bid refinement changes the affordable reference and the budget grid as well as the available bids.
- results/poisson.csv: Pilot with 500,000 independent trajectories for each price mechanism, seeds 412071 and 412072. Rival types and bids drawn independently at each arrival use the fixed projected conjecture. Mean and standard error use independent trajectories. The policy and clocks follow the same implementation as in matched populations. This is a fixed-policy diagnostic with its own sampling error.
- results/selection.csv: full rival-type and bid integration at each fixed own bid at entry.
- results/budgets.csv and results/commitments.csv: common initial budget experiments with the best constant target and all individual target evaluations under a fixed uniform-KL conjecture for each design.
- figures/numerics.pdf: fixed 41-node, 24-cell tick refinement and finite-market profit minus the independent Poisson reference, multiplied by 1,000. Bars span ±1.96 combined Monte Carlo standard errors under independent reference and finite simulation streams.
- results/numerical_checks.txt: reproducibility tests, including reaggregation from all replications and feasibility of prices and policies.

Small projected residuals and numerical sensitivities supply diagnostics. An exact continuous-game equilibrium argument is separate. All simulated calculations are conditional on stated synthetic primitives.

## Additional checks

    python information.py
    python verify_regions.py

The first command fixes each baseline rival law in turn and computes the one-auction variance decomposition in results/information.csv. The second uses only standard-library fractions to check the twelve analytical regions in Table 2 of the article. Its full coefficient record is in results/regions.json. Run with assertions enabled.

## Low-temperature certificates and anchors

The analytical tests use the exact clock. The projected experiments use one arrival at most per time cell. The two calculations share a bid menu but do not use each other's outputs.

    python verify_sharp.py
    python check_ratios.py
    python verify_mixture.py
    python verify_continuum.py
    python anchor_performance.py
    python refine_anchor.py

The first command writes results/sharp_certificate.json. Divide the stored arrays, the upper ratios and the conditional bid bounds by 10,000,000. The parameters emin, emax, eta_min, H_max and weight use 1,000 as denominator. The win-value perturbation uses one million. The field weight is the base of the positive-budget weighting formula. The arrays lower_bid and upper_bid enclose the endogenous conditional probabilities after nine passes. The slab rows are in increasing time order. The integer proof uses inclusive time sums with an upward-rounded interval width. The Decimal audit checks the original interval length, which is weakly shorter. The field worst_budget_test recomputes J and W on the final box with worst budgets and without the fresh-history improvement there. It retains the earlier enclosure steps.

The two concentration calculations produce results/mixture_certificate.json and results/continuum_certificate.json with ratios rounded upward to six decimals. The last two commands produce results/anchor_performance.csv and results/refine_anchor.csv. The column original denotes the truncated Gaussian centered at 0.10 with scale 0.05. Each monetary optimum faces the same market as the corresponding regularized policy. Changing the population reference changes that market. Ratios of profits are not welfare measures.

## Smaller budget and longer campaigns

Run verify_budget.py to reconstruct results/tight_budget_certificate.json, then check_budget_ratios.py to audit its six comparisons. The integer scale is 10,000,000. The parameters emin, emax, eta_min, H_min, H_max and weight use 1,000 as denominator. The win-value radius is stored in millionths. The conditional boxes are indexed in forward time. There are 56 intervals for the uniform reference and 36 and 40 intervals for the two Gaussian designs. Every region has H at least 0.99. The balance starts at eight ticks. The ninth balance index is a separate fresh state with no previous auction. The exact clock can have any number of arrivals.

Run dynamic_horizons.py after budgets.py and then run check_horizons.py. The results/dynamic_horizons.csv file covers both payment rules, budgets 0.20 and 0.40, H equal to 1, 3 or 5 and three pairs of temporal and posterior resolutions. The share of restricted opportunities is the expected count of opportunities with predecision balance below the bid cap divided by the expected opportunity count. The relative gain is the monetary best response less the best clipped fixed target, divided by the monetary best response. Both policies face the same computed rival distribution in each market. The population policy is the uniform-reference regularized response.



## Precision experiment for Figure 4(b)

The 30-market and 500,000-campaign pilot files remain for comparison. After experiment.py and comparisons.py, run

    python finite_precision.py
    python poisson_projection.py
    python report.py

The first command creates results/matched_precision_raw.csv (one row per market), results/independent_precision_blocks.csv (independent block summaries), and their pooled summaries results/matched_precision.csv and results/independent_precision.csv. Use --summaries-only to reaggregate the archived inputs. There are 4,096 new independent markets for each of the six price and size combinations. For mechanism index j = 0 (first) or 1 (critical), the matching seed is 710000 + 10000*j + N. Each rule has 32 independent blocks of 256,000 campaigns, seeded at 810000 + 1000*j + i for i from 0 to 31. Pooled independent-campaign variances retain within- and between-block variation. Pointwise bands use 1.96 combined standard errors. Bonferroni intervals use the normal quantile at 1 - 0.05/12 for six two-sided comparisons. Population sizes share a reference mean within each rule. The pilot and new simulations are separate.

The second command produces results/poisson_projection.csv with fourth-order Runge–Kutta evaluations of the deployed policy and its fixed filter. The frozen calculation uses fresh rivals from the projected flow. The endogenous calculation replaces the actual rival distribution by the currently induced type–bid law while keeping the bidder's policy and update rule fixed. True type is tracked separately from the internal posterior. These are deterministic forward diagnostics, without reoptimization. The highest-resolution run uses 641 posterior nodes and two steps per cell. The 24 time cells and 41 decision-policy nodes are always fixed. The final command reaggregates both experiments and regenerates figures/numerics.pdf.


## Seller revenue in Table 4

Run python seller_revenue.py after experiment.py and certificate_examples.py. It checks all eight rows of the article's monetary table, recomputes flows to a tighter tolerance and reprices each set of bid profiles under both mechanisms. In results/seller_revenue.csv, seller_per_auction is twice campaign spend divided by expected retained arrivals. The pair_first and pair_critical columns give the respective payments averaged over independent pairs of type–bid draws from the indicated market's flow. Revenues include auctions where nobody bids. Gross_value is per campaign. The last columns provide the gross value per auction and the direct payment check.

## Theorem 1 and Proposition 1 across horizons

Run python verify_theorem1_horizons.py to reconstruct the table in Section 3.3 of Online Resource 2. Use Python with assertions enabled. All arithmetic affecting the verification is rational. The program works in the unit coordinate y = x/H = t/T, so both integrals include the horizon multiplier H. Keep the unperturbed spans, normalized KL and k = η = m = 1. Here m is the multiplier in the contraction operator.

The 14 records in threshold_witnesses.json supply the following inputs.

- H and rule identify the horizon and the payment rule. Critical denotes the disclosed critical price.
- eps is the proposed grid minimum on a 0.005 grid. kappa is the certified upper factor. weight lists four monomial coefficients, in ascending order, with constant term one and nonnegative remaining coefficients. Bernstein coefficients of kappa times the weight minus its image under the operator are checked on the full interval, subdividing at dyadic midpoints where needed. A negative coefficient alone is inconclusive.
- support lists pairs [i,a] for a positive integer mass a at y = i/1000. At eps minus 0.005, each of the four monomials has a strictly positive weighted sum of its operator image less the original monomial. These finite sums exclude every proposed weight with nonnegative monomial coefficients of degree at most three at the preceding grid point. Monotonicity then rules out all lower grid points in this class.
- lower_units and upper_units are endpoints in units of 0.0001 for the all-weight comparison. For n_lower or n_upper the program computes p = K^n 1 and Kp at the corresponding endpoint. At common Bernstein degree 3(n+1), the verifier checks strict positivity of the coefficients of p and bounds every paired ratio. At the lower endpoint the minimum exceeds one. At the upper endpoint the maximum is below one.

The file results/theorem1_horizons.csv includes both bounds for all admissible weights, the polynomial grid minima, contraction factors, the three nonconstant coefficients and the powers. The lower-endpoint ratio and the minimum normalized exclusion margin round down. The upper-endpoint ratio and percentage gap round up. The denominator for the percentage upper bound is the lower endpoint of the all-weight bracket. The verifier checks the 3.67 percent bound before rounding.

Candidate weights were obtained by numerical search. A finite linear program proposes nonnegative masses summing to one on the 1,001 equally spaced nodes. Its objective maximizes the smallest of the four weighted sums. Integer rescaling and removal of zero masses supply the stored candidates. Neither numerical optimization nor a spectral approximation enters the proof. Only the upper certificates extend uniformly to smaller horizons, smaller endogenous shares and higher temperatures. The lower obstructions are for the fixed operator at the stated horizon and full exposure. They make no claim of multiple equilibria at lower temperatures.

The second program verify_thresholds.py independently locates the two unit-horizon brackets by bisection and exact polynomial tests. It uses the span constants at H = η = k = m = 1 and writes results/thresholds.json. Its temperature endpoints use units of 0.0001 and ratio bounds use units of 0.0000001. In contrast, check_horizons.py audits the projected numerical experiments in Online Resource 1B.

## Map of joint parameter bounds in Figure 3

The 70 rows of tiles.csv specify the boxes. The second rule is the disclosed critical price. G0 denotes the Gaussian reference centered at 0.10 with width 0.05, restricted to affordable actions. The three temperature, horizon and share fields use integer thousandths. Each horizon field is an inclusive ceiling with no positive lower cutoff. The winning-value error is in millionths. The last field counts enclosure passes. The cases have the following purposes.

- map covers 46 boxes for Figure 3. The window is [0.50, 1.50] by [0.10, 0.20]. Each temperature band has width 0.01. No interpolation is used.
- local and high supply the last four rows of Table 3.
- middle and short supply additional error comparisons in Online Resource 2.

Run python verify_tiles.py to rebuild every invariant box and all enclosures from the primitive inputs. Results are saved in results/tiles.json using units of 10^-7 for upper, box and slabs. Each box gives lower and upper conditional probabilities by type. The eight slab columns are the full-information gap coefficient Upsilon, J, W, B, the pooled information coefficient, the time weight, the bound on the action score and the final ratio. The endogenous share has already been applied to J, W and the information coefficient. The final ratio is rounded up. Run python check_tiles.py to audit the final comparison and closed-rectangle coverage and python plot_tiles.py to regenerate figures/coverage.pdf. The audit includes a separate 60-digit calculation of the final ratios. The gray areas show where the displayed boxes provide no guarantee.

## Causal contrasts, interference and disclosure

The disclosure experiment in Section 10 of the article uses causal_disclosure.py. The regularized response is evaluated for the stated information regime. The profit columns exclude entropy costs. The tagged campaign starts at its true type and uses the hidden-market rival kernels. When every campaign is informed, a separate population solve determines the new kernels. The program checks the forward values against a direct known-type recursion on balances, and records the decomposition of gross value, spend, wins, profit and regularized utility in results/causal_disclosure.csv. The additional four continuous-time uniqueness checks use verify_disclosure.py and results/disclosure_certificate.json. These do not replace the 70 original boxes or alter the coverage map.

The files causal_market.py and causal_pairs.cpp use normalized Poisson time. The focal campaign has unit rate and each of the N−1 others is equally likely at its two opportunities. The other pairs together have rate (N−2)/2. Each block contains 8,192 markets. The 512 blocks for each rule and population size are consecutive draws of the same stream. The mt19937_64 seed is 1830000 + N for first price and 1831000 + N for critical price. The simulator draws the first two focal times in advance and runs all necessary events up to the second settlement or the horizon. Once the tagged campaign abstains forever it earns no further incremental profit.

Each row in results/causal_market_blocks.csv is a vector of per-market means, including zero returns for missing opportunities. The columns arrive, offered and second give frequencies of at least one focal arrival, assignment of a first positive bid and at least two arrivals. true_first is the counterfactual first net expected reward averaged over simulated profiles. ipw_first and ipw_second are the two propensity-weighted terms in Online Resource 1B. attributed is the naive win-only estimate. baseline_win is 0.1 times the simulated first-win frequency under the positive assignment. interference integrates the conditional change at the second auction over all potential opponents, their action laws and tie draws using shared histories up to the first assignment and paired histories thereafter. unchanged records the unconditional fraction of markets with a second arrival and zero conditional difference. The second result file, results/causal_market.csv, combines the two terms, gives standard errors across independent blocks and checks paired errors. Sampling uncertainty in a single finite market and structural projection errors are outside these Monte Carlo standard errors.

## Conditional sensitivity to archived estimates

The program empirical_transport.py reconstructs group effects, the Gaussian perturbation radius and the two price proxies. It computes 16 numerical equilibria, including the four value corners per rule. It exports results/transport_summary.json and results/transport_equilibria.csv. Equation (21) in the article gives a separate bound at H=0.15 for the exact continuous-time game. The reported short-horizon radii bound the movement around the exact fitted equilibrium. They do not control the projection error.

At H=1, transport_bounds.py recomputes 12 intersections of the bid-probability enclosure and a final time-dependent response. It specializes the interval routines from verify_tiles.py to a fixed background distribution and two intercept intervals. It stores conditional simplex bounds and bid and profit bounds at integer scale 10^7 in results/transport_bounds.json. The routine check_causal.py evaluates the final extrema independently with rational arithmetic, after relaxing the equality of own and rival conditional laws within the same time interval. No numerical grid of beliefs or assumed limit on the number of arrivals enters this calculation. The results are conditional on the mapping and the two imputations in transport_inputs/README.md.

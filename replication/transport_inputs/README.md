# Aggregates for the conditional transfer exercise

From the replication directory, run the following command.

    OPENBLAS_NUM_THREADS=1 python empirical_transport.py

It reads the two small Criteo moment arrays and the iPinYou counts beside this file. It reproduces results/transport_summary.json and results/transport_equilibria.csv. The program performs 16 projected equilibrium calculations. The uncertainty calculation conditions on the fitted models, group partition, transport specification and selected price proxy. No individual records are distributed. The results describe a hypothetical market.

## Provenance and reproducibility

The aggregates come from the author's earlier Causal_Valuation_Replication_Code_Clean.zip archive, SHA-256 45505edb1f2954ea8482ace3acc8428c43249c33e510075eacab87ee5ebdaa31. The archived results/criteo_group_review/moments_clip0.02_{low,high}.npz files are reproduced byte for byte. The iPinYou counts come from results/floor_censored.json, SHA-256 3c4a6c32b362fa6f65d1b96336f910ed732d326dccd34fafe105b7b9e6a0950a. Multiplying cdf_naive at 75 and 225 by the number of unique bids and rounding recovers the first two counts. Multiplying floor_bound_share_floor_ge at those cutoffs by the number of binding wins and rounding recovers the two ambiguity counts. The binding count itself is the nearest integer to n_wins times floor_binds_won.

The reported replication starts at these archived aggregate inputs. For an optional new fit, obtain the data from their providers under the applicable terms. From the replication directory, supply paths to the gzip CSV and two bzip2 files in the following command. Specify an output directory that does not already exist. Either dataset argument can be omitted. The Criteo refit is memory intensive. Fitted results can vary with platform and library versions. The archived fit used Python 3.12.14, NumPy 2.3.5 and scikit-learn 1.8.0. The optional reconstruction also requires pandas.

    python transport_inputs/rebuild_inputs.py --out refit --criteo PATH_TO_CSV_GZ --ipinyou PATH_TO_BID_BZ2 PATH_TO_IMP_BZ2

## Criteo uplift v2.1

- Diemert et al., A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling, https://arxiv.org/abs/2111.10106
- Release and correction notice at https://ailab.criteo.com/criteo-uplift-prediction-dataset/
- Compressed file SHA-256 2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc

Each row records eligibility Z, any exposure D, a visit Y and twelve covariates. Controls have D=0. The fit randomizes two folds at seed 3. Four histogram gradient boosting classifiers (at most 200 iterations, random state 0) estimate eligibility e, treated exposure d, treated visits m1 and control visits m0. Each training sample contains up to two million eligible rows for its regression, with all controls in the m0 fit. An out-of-fold score (m1 − m0)/max(d,0.001) above the pooled median 0.0933991483 defines the high group. The propensity is clipped to [0.02,0.98] with no trimming.

Each file stores group size n, a vector of 11 sample means and its estimated covariance (sample covariance divided by n). The columns in order are

    ZY, (1-Z)Y, ZD, Z, 1-Z,
    ZY/e - (1-Z)Y/(1-e), ZD/e, m1-m0, d,
    m1-m0 + Z(Y-m1)/e - (1-Z)(Y-m0)/(1-e), d + Z(D-d)/e

The final two means are the adjusted intent-to-treat effect on visits and the first stage. Their ratio estimates the effect on visits for users whose exposure is induced by eligibility under conditional assignment, overlap, exclusion, consistency, one-sided noncompliance and no interference. Test membership is unavailable. The observed exposure window need not correspond to any single impression. A Gaussian approximation for each group mean uses the full joint covariance so the numerator and denominator move together. The paired group ratios use 10,000 independent draws in each group with seeds 20261102 and 20261103. The intervals condition on group membership and fits. They omit uncertainty from relearning either, unknown test membership and transport.

## iPinYou

- Zhang et al., Real-time Bidding Benchmarking with iPinYou Dataset, https://arxiv.org/abs/1407.7073
- Competition data at https://contest.ipinyou.com/ under training1st, 20130316.

The platform entered 2,060,266 auctions at bid 300. Removing 552 repeated impression identifiers leaves 1,395,393 winning IDs. The bid log provides floors. Payments are available after wins. The paid proxy bins wins at 75 and 225 and puts all losses in a separate tail bin. Under payment equal to the maximum of rival bid and floor, floors conceal some rival bids. For each interior cutoff, wins below the cutoff give the lower count. Adding binding wins with a floor at or above the cutoff gives an upper count if losses imply a rival bid at least 300. The alternative proxy puts all floor-bound wins in the lowest bin. Both proxies keep losses separate. No click-rate assumption enters.

## Mapping to the auction

The illustrative winning value is 0.04 + 0.80 times the group visit effect + 0.35 times the competing bid. The offset and scale were chosen to align this scenario with the benchmark and held fixed in the sensitivity calculation. Equal shares, persistent types, the conversion into money and the slope are imposed. The two sources do not jointly identify any of them. The background accounts for 10% of encounters. Its four bins map to 0.025, 0.10, 0.175 and 0.20 using the three bin midpoints scaled by 0.20/300 and a capped loss bin. Background types have equal shares independently of this bid.

The uniform radius 0.0094 rounds up the 95th percentile of the maximum centered fitted value deviation across the two groups. Adding the maximum difference between fitted and benchmark intercepts keeps the full value box inside 0.016. At one expected opportunity and regularization 0.12 the Gaussian-reference certificate therefore covers the entire box. Four numerical corner solves are sensitivity examples only. At 0.15 expected opportunities and regularization 0.20 the general comparison with w=1+x/H gives an additional stability guarantee. The bound applies to the change between exact continuous-time equilibria with the same background. The projection error and the difference between the two background proxies are separate. Average bid includes abstention. Profit is per campaign over its horizon.

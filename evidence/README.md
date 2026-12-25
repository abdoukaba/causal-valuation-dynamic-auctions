# Eligibility, competing campaigns and partial disclosure

This directory contains the eligibility analysis for Section 2 and the adoption simulations for Section 11. All commands here start in the evidence directory. The auction checks and independent commitment calculations run from the adjacent replication directory. The analyses use different units and share no estimated coefficients.

## Quick start without individual data

Work from the directory containing this README. Use Python 3.12.16 with the pinned versions in requirements.txt. Running in a fresh copy is recommended because outputs are overwritten.

    python -m pip install -r requirements.txt
    python source/check.py
    python source/rival.py
    python source/charts.py
    python source/certificate/verify_disclosure.py --check

The paper contains rounded, manually typeset results. check.py validates selected headline quantities, the quota recursion and cutoff objective, all 36 paired differences and the aggregate adoption identities. It tests the cutoff objective against exhaustive enumeration on small blocks. The plotted series are read directly from the CSVs. The paper uses figures/horizons.pdf and figures/adoption.pdf. For a fresh numerical run of all 32 adoption cases use the command below.

    OPENBLAS_NUM_THREADS=1 python source/saturation.py

## Full replication with individual data

Obtain the original gzip release from Criteo AI Lab under its data terms. Use criteo-research-uplift-v2.1.csv.gz, 311,422,618 bytes. The exact compressed SHA-256 is 2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc. The script checks the checksum, sample size and column order. Other releases or repackaged copies may have different bytes. The provider's landing page also describes an older version. The v2.1 file contains 13,979,592 users and 12 features.

- Provider and terms at https://ailab.criteo.com/criteo-uplift-prediction-dataset/
- Dataset information at https://huggingface.co/datasets/criteo/criteo-uplift
- Design and privacy details at https://arxiv.org/abs/2111.10106
- Cite Diemert, Betlei, Renaudin and Amini (2018), A Large Scale Benchmark for Uplift Modeling, AdKDD and TargetAd Workshop, and Diemert et al. (2021). Follow the provider's CC BY-NC-SA 4.0 conditions for the licensed data. This archive excludes the original observations, fitted individual predictions and identifying records.

Run in a private working copy from the package root. The full pipeline needs several GB of memory and a multi-core CPU. It writes a local individual-level cache in private/eval.npz. Keep that folder private. Small floating-point differences can occur with different packages or hardware.

    bash run.sh /absolute/path/to/criteo-research-uplift-v2.1.csv.gz

The execution order is fit, evaluate, tune, replay, sensitivity, rival, saturation, charts, check, certificate audit. Each Python stage is in source/. The final two numerical exercises use no Criteo inputs. Original versions of the aggregates are in the distributed archive. The top-level SHA256SUMS records their integrity before any rerun. File hashes for regenerated figures can vary with creation dates.

## Result guide

- Table 1 and Figure 1 use results/policies.csv, contrasts.csv, family.csv and tuned.csv. For the main comparison use horizon 20, slots 4, estimator aipw and score dr. Counts are per 100,000 incoming users. Policy values are incremental to zero eligibility. Gaps are paired policy differences. The acceptance column named accept is the qualifying share before forced filling and exhaustion. Each rule fills the full quota.
- Table 15 in Online Resource 2 uses counts.csv, diagnostics.json and propensity.csv. Scores are dr for a regression of the augmented outcome, risk for the eligible outcome model and difference for the difference between outcome models. dp means dynamic programming. fixed uses the quota percentile, pace the remaining quota fraction and batch the top scores after all users are known. uniform is integrated over random assignment of the exact quota. Estimated propensity AIPW is the main estimator. constant uses the training allocation share, ipw omits regression augmentation and raw uses inverse weights at the training share.
- thresholds.csv records the dynamic decisions. scores.csv compares predicted score totals and the fraction switched in each direction. orders.csv has the original order at zero plus 20 permutations. The additional optimized thresholds were designed after viewing the baseline results. family.csv includes a Holm correction over the 36 optimized fixed comparisons. The original, exploratory design is in source/design.md.
- Table 17 in Online Resource 2 uses selection.csv. Each hypothetical selection ratio equals conditional inclusion for a converter divided by inclusion for a nonconverter in one arm, held constant across features. The response transformation holds the released covariate distribution and policies fixed. The resulting first-order estimates cannot restore the unknown original population.
- source/jd_inputs.csv transcribes focal coefficients, rival interactions and robust interaction standard errors for all 16 campaigns from Table 4 in Waisman, Sahni, Nair and Lin, March 2024 preprint, https://arxiv.org/pdf/1903.11198v4. results/rival.csv reports average visits per 1,000 users and the change when conditioning on rival eligibility. Its intervals pertain to changes only. The omnibus p-value is from the authors' clustered analysis and cannot be reproduced from the public table alone.
- Figure 5 uses saturation.csv. Each first or second row label indicates the payment rule, M the time cells and P the belief nodes. The second rule is the quality-adjusted critical price. A market share alpha knows its quality at entry. The mixture changes initial beliefs in a shared response problem. The solver preserves mass, checks monetary accounting, recomputes both cohort flows and verifies the population identity. Profit is reported before KL costs. Prices and profit are in model units.
- source/experiment.py is the solver extracted from the author's earlier auction project. The new partial adoption grid uses source/saturation.py. The optional certificate directory reproduces the earlier project's continuous-time interval checks for the stated disclosure benchmark. The --check flag checks stored final inequalities in rational arithmetic. Omit it to regenerate enclosures with verify_tiles.py. These checks do not certify numerical discretization error or empirically identify adoption responses.

## Interpretation

The split and the comparison using an optimized fixed cutoff are exploratory. The original records do not supply user order, monetary costs or disclosure assignment. The family of 36 optimized contrasts was examined after the initial comparison. The conversion comparisons are on the release scale. The partial-adoption results in model units use no experimental data as inputs.

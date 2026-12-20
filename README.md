# Who Is Still Missed? Fairness Mitigation Trained on Diagnosed Diabetes and the Detection of Undiagnosed Adults by Income, NHANES 1999 to 2023

Code and aggregated results of the study **Who Is Still Missed? Fairness Mitigation Trained on Diagnosed Diabetes and the Detection of Undiagnosed Adults by Income, NHANES 1999 to 2023** (MS-2026-008).

Author: Mowafaq Salem Alzboon, College of Applied Medical Sciences, Amman Arab University, Jordan (m.alzboon@aau.edu.jo).

## Contents
- `code/` — the analysis code that produced the results.
- `results/tables/` — the frozen result tables reported in the paper (aggregated numbers only; no individual-level records).
- `SHA256SUMS.json` — SHA-256 fingerprint of every file in this repository.

## Data
CDC National Health and Nutrition Examination Survey (NHANES) public files. The source data are public and are not redistributed here; the code reads them from their public sources.

## How the analysis was run
What the code that produced the result tables actually did (power.py and confirm.py, run 20261219-003402). Where the
METHODOLOGY plan says something else, THIS wins: the Methods describe what was done, not what was planned.

- Cohort: NHANES adults aged 20 or more with an HbA1c result and an answer of yes, no or borderline to the diabetes
  question (DIQ010); pregnant women excluded. Reported diagnosis = DIQ010 yes. Any diabetes = reported diagnosis or
  HbA1c >= 6.5%. Undiagnosed = no reported diagnosis and HbA1c >= 6.5%.
- Income: family income-to-poverty ratio, low < 1.3, middle 1.3 to < 3.5, high >= 3.5; adults with no ratio reported are
  left out of the analysis. The estimands compare the low and the high group.
- Partitions: Confirmation A = cycles 1999-2000 to 2009-2010; Confirmation B = 2021-2023; the development window
  2011-2012 to 2017-March 2020 was used only in the pilot. The two confirmation partitions are never pooled row by row.
- Survey design: mobile examination centre weights, WTMEC4YR for 1999-2002, WTMEC2YR for 2003-2004 to 2009-2010 and
  for 2021-2023, WTMECPRP for 2017-March 2020; each cycle's weight is rescaled by the share of the partition's years it
  covers. Strata and PSUs are SDMVSTRA and SDMVPSU, made unique within each cycle. No separate blood-measure weight was used.
- Predictors (one specification only, no variants): age, body mass index, waist circumference and mean systolic blood
  pressure (standardised, missing values set to the median with a missing indicator), sex, family history of diabetes,
  ever smoking (each with a missing category) and education in five levels plus missing.
- Models: weighted logistic regression (scikit-learn, max_iter 2000) fitted on reported diagnosis. Mitigation:
  Fairlearn ExponentiatedGradient with the EqualizedOdds constraint (eps 0.02, at most 50 iterations), sensitive feature
  = income group (low, middle, high); since its constraints take no sample weights, the survey weights enter through a
  weighted resampling, with replacement, of the training rows.
- Cross-fitting: five folds split by PSU (GroupKFold), one fold assignment per fit; out-of-fold scores are used.
- Operating point: one threshold for the base model and one for the mitigated model, each set on the out-of-fold scores
  of the whole partition so that the weighted sensitivity for reported diagnosis is 0.80. No second operating point.
- Uncertainty: Rao-Wu rescaled bootstrap of PSUs within strata, 200 replicates per partition, every replicate refits the
  models, the mitigation and the threshold; the standard error is the SD of the replicates; within a partition the 95%
  interval is the percentile interval; the pooled estimate is the inverse-variance combination of the two partitions,
  with normal intervals (estimate +/- 1.96 SE for 95%, +/- 1.645 SE for 90%).
- Tests: H2 is the only test, two one-sided tests of equivalence at margin 0.05 (90% interval inside -0.05 to 0.05). H1 and
  H3 are estimates only.
- NOT run, so not described as done: analyses by race or ethnicity, the measurement-model sensitivity analysis, net
  benefit, a flag-rate operating point, false positive rates, the semi-synthetic label-noise simulation, the stricter
  confirmed-undiagnosed label with fasting glucose (126 mg/dL). Mention them at
  most as not carried out.
- Scoring of the mitigated (randomized) classifier: the score is the expected probability, the sum over the
  ExponentiatedGradient predictors of weight x predict_proba (equivalent to the expected value, not a sampled
  prediction); the threshold is then applied to that score.
- Within-partition intervals: 95% = 2.5th to 97.5th percentiles and 90% = 5th to 95th percentiles of the 200 bootstrap
  replicates (no replicate failed in either partition). Pooled intervals are normal (estimate +/- 1.96 or 1.645 SE).
- Analytic rows: 25,660 adults in 1999-2010 and 4,996 in 2021-2023 (income reported).
- T6 (gap reductions) and T7 (heterogeneity, Cochran Q with 1 df and I2, from the partition estimates and bootstrap SEs)
  are computed from the frozen output confirm.json of the same run; T6 has point values only (no intervals).
- Revision after review, part 1 (revision.py sens, Kaggle run nhanes-rev-sens-008, 100 Rao-Wu replicates per partition,
  EXPLORATORY/DESCRIPTIVE; the locked confirmatory analyses are unchanged):
  T8 = design (strata and PSUs per partition: 89 and 180 in 1999-2010, 15 and 30 in 2021-2023) and weighted prevalence of
  diagnosed and undiagnosed diabetes by income group; T9 = spread of H1-H3 over ten seeds of the fold assignment and the
  weighted resampling (point estimates only); T10 = sensitivity analyses: borderline answers excluded, borderline answers
  coded as diagnosed, missing income-to-poverty ratio set to low, set to high (H1-H3 per partition and pooled, 100
  replicates). These tables are ADDED: describe them as exploratory sensitivity analyses, never as confirmatory.
- Revision after review, part 2 (revision.py main, Kaggle run nhanes-rev-main-008, 1,000 Rao-Wu replicates per partition,
  EXPLORATORY/DESCRIPTIVE; the locked confirmatory H1-H3 of T4/T5 (200 replicates) stay the reported confirmatory result):
  T11 = per income group (low, middle, high) and model: TPR against each label, FPR against reported diagnosis and any
  diabetes, flag rate, PPV against any diabetes, undiagnosed adults found per 1,000 adults, all with bootstrap intervals;
  T12 = low-minus-high TPR and FPR gaps and their reductions (R_dx, R_any, FPR gap reductions) with intervals, pooled with
  Cochran's Q; T13 = weighted AUC and calibration slope and calibration-in-the-large of both models; T14 = H1-H3 with
  1,000 replicates and the Monte Carlo error of the 95% interval limits (a check of the 200-replicate intervals; the pooled
  H2 with 1,000 replicates is -0.0206, 90% interval -0.0456 to 0.0045, still inside the margin).
  The equalized-odds constraint also acts on FPR: the pooled low-high FPR gap fell from 0.0602 to 0.0093 against reported
  diagnosis (reduction 0.0502). These tables are ADDED: exploratory or descriptive, never confirmatory.

## License
Code: MIT License. Result tables: CC BY 4.0.

## Citation
Please cite the article (details will be added on publication) and this repository's DOI.

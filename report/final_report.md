# Fraud Transaction Anomaly Detection

## Project goal

This project compares statistical, unsupervised, supervised, and hybrid approaches for identifying fraudulent credit-card transactions in the European credit-card fraud benchmark. The task is an academic benchmark comparison, not a production banking system.

## Dataset and preprocessing

The verified dataset contains 284,807 transactions, 31 columns, no missing values, and 1,081 duplicate rows. It has 284,315 legitimate transactions and 492 fraud transactions, so fraud accounts for approximately 0.172% of observations.

The project uses one fixed stratified 70%/15%/15% train/validation/test split with random seed 42. A fixed split was saved and reused across the notebooks. Preprocessing and model fitting use training data only. Validation data selects model settings and thresholds. The test split is evaluated once after those decisions are frozen.

## Methods

- Z-score baseline: a feature-wise fraction of values beyond three training-set standard deviations.
- IQR baseline: a feature-wise fraction of values outside training-set 1.5-IQR fences.
- Isolation Forest: trained without fraud labels and fitted on training data.
- Random Forest: class-weighted supervised benchmark trained using fraud labels.
- Autoencoder: trained only on legitimate training transactions using reconstruction error.
- Equal-weight hybrid: average of percentile-normalized Z-score, IQR, Isolation Forest, and autoencoder scores.

## Validation comparison

The validation results are saved in `results/validation_comparison.json`. The validation threshold for each method was selected using maximum F1 except where the Random Forest candidate was selected using validation average precision.

## Final test results

The one-pass test evaluation is saved in `results/final_test_results.json` and `results/final_test_results.csv`; plots are in `figures/`.

The observed test results are:

| Method | Precision | Recall | F1 | PR-AUC | False positives | False-positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Z-score | 0.500 | 0.162 | 0.245 | 0.225 | 12 | 0.000281 |
| IQR | 0.453 | 0.324 | 0.378 | 0.291 | 29 | 0.000680 |
| Isolation Forest | 0.208 | 0.297 | 0.244 | 0.131 | 84 | 0.001970 |
| Random Forest | 0.966 | 0.757 | 0.848 | 0.829 | 2 | 0.000047 |
| Autoencoder | 0.424 | 0.338 | 0.376 | 0.354 | 34 | 0.000797 |
| Equal-weight hybrid | 0.412 | 0.284 | 0.336 | 0.288 | 30 | 0.000703 |

The Random Forest produced the strongest test-set benchmark, but it is supervised and therefore had access to fraud labels during training. It is not directly comparable to label-free anomaly detectors.

## Interpretation

- Rare-event metrics are more informative than accuracy because the data is heavily imbalanced.
- The test set contains 74 fraud cases, so small metric differences have meaningful uncertainty.
- The low false-positive rates correspond to substantial raw alert counts because of the large number of legitimate transactions.
- Z-score and IQR are interpretable but less effective than the supervised benchmark.
- Isolation Forest is a simple unsupervised method but produced a larger false-alert burden.
- The autoencoder and hybrid improve on the simple statistical baselines in PR-AUC and F1, but remain less effective than the supervised Random Forest.

## Limitations

- Features are anonymized, limiting operational interpretation.
- The dataset covers a short historical two-day observation period.
- It is a static benchmark and does not represent current or changing fraud behavior.
- It does not include time-varying deployment drift, concept drift, investigation cost, or missed-fraud cost.
- The available model artifacts should be reloaded with the pinned package versions to avoid estimator compatibility warnings.

## Reproduction

Run notebooks 01 through 06, using the project kernel and the fixed split, to reproduce training and validation decisions. Then run notebook 07 or `src/evaluate_final_test.py` once. Do not change model settings or thresholds after viewing test results.

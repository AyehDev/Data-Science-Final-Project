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

**Note on test-set exposure.** `results/statistical_baselines_test_results.json` records an earlier run of the Z-score/IQR test evaluation from before the Isolation Forest, Random Forest, autoencoder, and hybrid validation choices were frozen. Re-running produced identical Z-score/IQR figures, so this did not change those two methods' settings. Strictly, however, the test split was not held out until every method's decisions were frozen, since those early Z-score/IQR test numbers were visible beforehand. This is recorded here for transparency rather than treated as a numeric problem.

**Note on hybrid score normalization.** The hybrid score maps each component (Z-score, IQR, Isolation Forest, autoencoder) onto validation-split percentiles. Notebook 06 ranks the validation scores against themselves using pandas' tie-averaging convention; an earlier version of `src/evaluate_final_test.py` mapped test scores onto that same reference using a different, right-biased convention (equivalent to `scipy.stats.percentileofscore(kind="weak")`). This has been corrected to average the "strictly less" and "less-or-equal" counts (equivalent to `kind="mean"`), matching the convention used when the reference distribution was built. The fix moved 5 legitimate test transactions from false positive to true negative and is reflected in the hybrid row below.

The observed test results are:

| Method | Precision | Recall | F1 | PR-AUC | ROC-AUC | False positives | False-positive rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Z-score | 0.500 | 0.162 | 0.245 | 0.225 | 0.934 | 12 | 0.000281 |
| IQR | 0.453 | 0.324 | 0.378 | 0.291 | 0.946 | 29 | 0.000680 |
| Isolation Forest | 0.208 | 0.297 | 0.244 | 0.131 | 0.946 | 84 | 0.001970 |
| Random Forest | 0.966 | 0.757 | 0.848 | 0.829 | 0.956 | 2 | 0.000047 |
| Autoencoder | 0.424 | 0.338 | 0.376 | 0.354 | 0.945 | 34 | 0.000797 |
| Equal-weight hybrid | 0.457 | 0.284 | 0.350 | 0.288 | 0.952 | 25 | 0.000586 |

ROC-AUC is reported as a secondary metric per the project proposal (section 6.9). All six methods score between 0.93 and 0.96 ROC-AUC, a much narrower spread than their PR-AUC or F1 scores. This is expected under extreme imbalance: with 42,648 legitimate and only 74 fraud test transactions, ROC-AUC's false-positive-rate axis barely changes even when a method accumulates dozens of extra false positives, so it cannot distinguish the methods as well as PR-AUC does here.

**Training and scoring time.** Isolation Forest, Random Forest, and the autoencoder were explicitly timed around their `fit`/training-loop calls; Z-score, IQR, and the hybrid have no separate training step beyond the near-instant reference-statistic computation already covered by notebook 02, so no training time is reported for them.

| Method | Training time (s) | Test scoring time (s) |
|---|---:|---:|
| Z-score | — | 0.090 |
| IQR | — | 0.068 |
| Isolation Forest | 2.58 | 9.92 |
| Random Forest | 79.99 | 1.94 |
| Autoencoder | 44.18 | 1.79 |
| Equal-weight hybrid | — | 0.008 |

Scoring times were measured once on this machine and fluctuate with other system load (for example, Isolation Forest's scoring time varied between roughly 1.5 and 10 seconds across repeated runs in this project), so they should be read as rough orders of magnitude rather than precise benchmarks. Random Forest's training time reflects fitting both candidate parameter sets (the two `candidate_results` entries in `results/random_forest_config.json`); only the selected candidate's time is shown above.

The Random Forest produced the strongest test-set benchmark, but it is supervised and therefore had access to fraud labels during training. It is not directly comparable to label-free anomaly detectors.

## Threshold sensitivity (RQ4)

`src/threshold_sensitivity_analysis.py` sweeps alternative thresholds along the already-computed test precision-recall curve for Random Forest and IQR, without changing either method's frozen operating threshold. Results are saved in `results/threshold_sensitivity.json`/`.csv` and plotted in `figures/threshold_sensitivity.png`.

| Method | Target recall | Precision | False positives |
|---|---:|---:|---:|
| Random Forest | 0.50 | 0.974 | 1 |
| Random Forest | 0.70 | 0.981 | 1 |
| Random Forest | 0.80 | 0.909 | 6 |
| Random Forest | 0.90 | 0.082 | 753 |
| IQR | 0.50 | 0.180 | 173 |
| IQR | 0.70 | 0.047 | 1,102 |
| IQR | 0.90 | 0.010 | 6,931 |

Random Forest stays cheap in false alerts up to roughly 80% recall (6 false positives to catch 60 of 74 test fraud cases) but then falls off a cliff: reaching 90% recall needs 753 false positives, a more than 100-fold jump for one more decile of recall. IQR's false-alert cost rises much more smoothly but is already far more expensive than Random Forest at every shared recall level (for example, 173 vs. 1 false positive at 50% recall). This directly illustrates RQ4: threshold choice trades recall for alert volume non-linearly, and that trade-off's shape differs sharply between a supervised and a label-free method.

## Interpretation

- Rare-event metrics are more informative than accuracy because the data is heavily imbalanced.
- The test set contains 74 fraud cases, so small metric differences have meaningful uncertainty.
- The low false-positive rates correspond to substantial raw alert counts because of the large number of legitimate transactions.
- Z-score and IQR are interpretable but less effective than the supervised benchmark.
- Isolation Forest is a simple unsupervised method but produced a larger false-alert burden.
- The autoencoder reaches a higher PR-AUC (0.354) than every statistical baseline, and its F1 (0.376) is essentially tied with IQR's (0.378). The equal-weight hybrid, however, is slightly *below* IQR in both F1 (0.350 vs. 0.378) and PR-AUC (0.288 vs. 0.291): averaging in the comparatively weaker Z-score and Isolation Forest signals appears to dilute IQR's and the autoencoder's stronger individual performance rather than improving on them. All four label-free methods remain well below the supervised Random Forest.

## Research questions and hypotheses

Answered from the test results above (`results/final_test_results.json`) and the validation comparison (`results/validation_comparison.json`), per the project proposal's sections 4 and 4.1.

- **RQ1** (Z-score/IQR effectiveness): Modestly effective at best. Both keep false-positive rates very low (0.028%/0.068%) but miss most fraud (recall 0.162/0.324). IQR is clearly the stronger of the two on this dataset (F1 0.378 vs. 0.245; PR-AUC 0.291 vs. 0.225).
- **RQ2** (do Isolation Forest/autoencoder outperform the statistical baselines?): Only partially. The autoencoder has the best PR-AUC (0.354) among label-free methods, but its F1 (0.376) is marginally *below* IQR's (0.378). Isolation Forest performs *worse* than both statistical baselines on this dataset (F1 0.244, PR-AUC 0.131) despite being multivariate. So multivariate complexity alone did not reliably beat the simpler per-feature rules here.
- **RQ3** (does the hybrid improve on its individual components?): No, not on this benchmark. The equal-weight hybrid (F1 0.350, PR-AUC 0.288) scores below its two best components, IQR and the autoencoder, in both metrics. Averaging in the weaker Z-score and Isolation Forest signals diluted rather than complemented the stronger ones.
- **RQ4** (threshold effects): See the threshold-sensitivity section above. Precision degrades sharply and nonlinearly as the recall target rises, and the shape of that degradation differs substantially between the supervised and label-free methods.
- **RQ5** (performance vs. interpretability vs. cost trade-offs): Z-score/IQR are the most interpretable (simple per-feature rules) and need no explicit training step, but deliver the weakest detection quality. Random Forest is the most expensive to train (80 s) and the least directly interpretable per decision, but is by far the strongest detector. Isolation Forest and the autoencoder sit in between in training cost (2.6 s and 44 s respectively) without clearly beating the simplest statistical baseline (IQR) in F1 on this dataset, despite being harder to interpret than Z-score/IQR.
- **H1** (multivariate methods beat at least one statistical baseline in recall): **Supported.** Both Isolation Forest (0.297) and the autoencoder (0.338) exceed Z-score's recall (0.162), and the autoencoder also edges out IQR's (0.324).
- **H2** (hybrid improves the precision-recall trade-off over the best individual statistical method): **Not supported.** The hybrid's F1 (0.350) and PR-AUC (0.288) are both below IQR's (0.378, 0.291), the best individual statistical method.
- **H3** (deep learning will not necessarily outperform simpler models on every metric): **Supported.** The autoencoder's F1 is marginally below IQR's despite a clearly higher PR-AUC and recall, so it does not dominate the simpler baseline across every metric, consistent with limited training data and few labeled fraud examples.

## Limitations

- Features are anonymized, limiting operational interpretation.
- The dataset covers a short historical two-day observation period.
- It is a static benchmark and does not represent current or changing fraud behavior.
- It does not include time-varying deployment drift, concept drift, investigation cost, or missed-fraud cost.
- The available model artifacts should be reloaded with the pinned package versions to avoid estimator compatibility warnings.
- **Duplicate-row leakage:** the stratified split assigns rows independently of whether they are exact duplicates. Notebook 01 found 217 duplicate-row groups spanning both the training and test splits (3 labeled fraud) and 188 spanning training and validation (3 labeled fraud). A small number of test transactions are therefore identical to rows the models trained on, which likely makes the test metrics a mild optimistic upper bound rather than a strictly independent evaluation.

## Reproduction

Run notebooks 01 through 06, using the project kernel and the fixed split, to reproduce training and validation decisions. Then run notebook 07 (which runs `src/evaluate_final_test.py`, `src/plot_final_results.py`, and `src/threshold_sensitivity_analysis.py` in sequence) once. Do not change model settings or thresholds after viewing test results.

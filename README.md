# Fraud Transaction Anomaly Detection

This academic project compares statistical, unsupervised, and supervised methods for detecting credit-card fraud. It uses one historical dataset as a benchmark, not as evidence of performance in a production banking system.

See the [project plan](workflow%20scope/plan.md) and [step-by-step guide](workflow%20scope/step-by-step-guide.md) for the agreed scope and experiment protocol.

## Setup

Run these commands from the project root. Python 3.12 is a practical choice; `requirements.txt` pins the package versions.

1. Install Python and create a virtual environment.

   **Windows (PowerShell):**

   ```powershell
   py -3.12 --version
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python -m ipykernel install --user --name data-science-final-project --display-name "Python (Data Science Final Project)"
   ```

   If activation is blocked by PowerShell policy, follow your institution's guidance. Alternatively, run the commands using `.\.venv\Scripts\python.exe` instead of activating the environment.

   **macOS (Terminal, zsh or bash):**

   Install Python 3.12 first if it is missing, either from [python.org](https://www.python.org/downloads/macos/) Then:

   ```bash
   python3.12 --version
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python -m ipykernel install --user --name data-science-final-project --display-name "Python (Data Science Final Project)"
   ```

   The project runs completely on CPU; no GPU or special PyTorch build is needed. If installation fails because a pinned version has no build for your macOS or Python version, try Python 3.12 or check that package's release notes. 

2. In VS Code, install the Python and Jupyter extensions, open the project folder, and select **Python (Data Science Final Project)** as the notebook kernel. If using another environment, such as Conda, install the requirements and `ipykernel` in that environment and select its kernel instead.
3. Check the selected kernel by running this in a notebook cell:

   ```python
   import sys
   import joblib, numpy, pandas, sklearn, torch
   print(sys.executable)
   ```

   The executable should belong to the environment you selected. A GPU is not required.
4. Download the [European credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) after reviewing its access terms and place `creditcard.csv` in `data/`. The expected columns are `Time`, `V1`-`V28`, `Amount`, and `Class`; the expected dataset contains 284,807 rows and 492 fraud cases. Record any discrepancies.

The CSV is excluded by `.gitignore`. Do not commit the dataset or Kaggle credentials.

## Experiment protocol

- Use the saved stratified 70% training, 15% validation, and 15% test split and random seed `42`.
- Fit reference statistics, scalers, and models using training data. Select model settings and thresholds using validation data.
- The statistical methods do not use fraud labels for fitting. Isolation Forest and the autoencoder train on legitimate training transactions; Random Forest is a supervised benchmark trained with labels.
- Keep model choices frozen before final test evaluation. **Earlier Z-score and IQR test results already exist**, so the test split has previously been evaluated and should not be described as untouched. Document this exposure and do not tune against those results. The train/validation/test split also has some duplicate-row overlap (see `report/final_report.md`'s Limitations section), which should be read as a mild caveat on test-set independence.
- Report precision, recall, F1, average precision (PR-AUC, the primary rare-event ranking metric), ROC-AUC (secondary, per the proposal), false-positive rate and count, and confusion matrices. Accuracy is supplementary for this imbalanced dataset.

## Notebook workflow and completed work

Run notebooks from top to bottom in fresh kernels, in the order below. Notebooks 02-06 load the saved split rather than relying on a shared notebook session. Running a notebook again can overwrite its saved artifacts in `results/`; preserve the existing experiment records before rerunning if they are needed for comparison.

1. [Data audit and exploratory checks](notebooks/01_data_aduit_and_exploratary_check.ipynb) - loads the dataset, inspects data quality and class imbalance, produces exploratory plots (class counts, amount/feature distributions and boxplots, a feature-correlation heatmap, and an outlier-threshold-vs-flagged-count sweep), checks for duplicate-row leakage across the split, and saves `results/split_indices.npz`.
2. [Statistical baselines](notebooks/02_statistical_baselines.ipynb) - computes Z-score and IQR scores, selects validation thresholds, and saves training statistics and validation results in `results/statistical_baselines.json`.
3. [Isolation Forest](notebooks/03_isolation_forest.ipynb) - trains an anomaly detector and saves its model, validation-selected threshold, validation PR-AUC/ROC-AUC, and training time.
4. [Random Forest](notebooks/04_random_forest.ipynb) - trains and compares class-weighted supervised models and saves the selected model, validation metrics (including ROC-AUC), and training time. Training takes roughly 1-2 minutes.
5. [Autoencoder](notebooks/05_autoencoder.ipynb) - trains a small PyTorch autoencoder and saves its weights, scaler, validation metrics (including ROC-AUC), and training time.
6. [Hybrid and validation comparison](notebooks/06_hybrid_and_validation_comparison.ipynb) - combines four percentile-ranked anomaly scores with equal weights, selects a validation threshold, and saves `results/validation_comparison.json` (precision/recall/F1/PR-AUC/ROC-AUC for all six methods) and `results/hybrid_rank_reference.npz`.
7. [Final test evaluation](notebooks/07_final_test_evaluation.ipynb) - runs, in order, `src/evaluate_final_test.py` (applies every saved validation threshold once to the untouched-except-as-noted test split and writes `results/final_test_results.json`/`.csv` and `results/final_test_scores.npz`), `src/plot_final_results.py` (saves precision-recall curves, a method-comparison bar chart, and confusion matrices to `figures/`), and `src/threshold_sensitivity_analysis.py` (a read-only sweep of alternative thresholds for Random Forest and IQR, saved to `results/threshold_sensitivity.json`/`.csv` and `figures/threshold_sensitivity.png`; it does not change any frozen threshold).

Notebook 07's cells use relative `%run` paths, so its kernel working directory must be `notebooks/`. Each underlying script can also be run directly from the project root, e.g. `python src\evaluate_final_test.py`. Do not run these as a setup check: they evaluate the test split and write results. `src/evaluate_statistical_baselines.py` and its `results/statistical_baselines_test_results.*` outputs are an earlier, superseded Z-score/IQR-only test run kept for the test-set-exposure note in `report/final_report.md`; `src/summarize_dataset.py` is a standalone data-quality summary used to produce `results/data_quality_summary.json`.

The [final report](report/final_report.md) documents the completed validation and test results, the threshold-sensitivity (RQ4) analysis, explicit answers to the proposal's research questions and hypotheses, and the project's limitations, including duplicate-row leakage between splits.


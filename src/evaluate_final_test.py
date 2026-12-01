import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn


SEED = 42
BATCH_SIZE = 2048
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
RESULTS_DIR = PROJECT_ROOT / "results"


class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, values):
        return self.network(values)


def evaluate_scores(y_true, scores, threshold, scoring_seconds, training_seconds=None):
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    result = {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
        # ROC-AUC is reported as a secondary metric per the project proposal
        # (section 6.9); PR-AUC (average_precision) is the primary rare-event
        # ranking metric because ROC-AUC is optimistic under extreme
        # class imbalance.
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_positive_count": int(fp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "test_scoring_seconds": float(scoring_seconds),
    }
    # Z-score, IQR, and the hybrid combination have no separate "training" step
    # beyond the near-instant reference-statistic computation in notebook 02,
    # so training_seconds is omitted for them rather than reported as zero.
    # Isolation Forest, Random Forest, and the autoencoder pass their recorded
    # fit time from their saved config files.
    if training_seconds is not None:
        result["training_seconds"] = float(training_seconds)
    return result


def reconstruction_scores(model, values):
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(values), BATCH_SIZE):
            batch = torch.from_numpy(values[start:start + BATCH_SIZE])
            errors = (model(batch) - batch).pow(2).mean(dim=1)
            scores.append(errors.cpu().numpy())
    return np.concatenate(scores)


def percentile_from_reference(test_scores, reference_scores):
    """Map new scores to percentiles of a fixed validation-split reference.

    Notebook 06 normalizes the validation scores against themselves using
    pandas' ``rank(method="average", pct=True)``, which breaks ties by
    averaging the tied ranks. Using only ``searchsorted(..., side="right")``
    here (equivalent to scipy's ``percentileofscore(kind="weak")``) applies a
    different, right-biased convention to test scores, which shifted 5 test
    transactions' hybrid scores across the frozen validation threshold.
    Averaging the "strictly less" and "less-or-equal" counts below matches
    scipy's ``percentileofscore(kind="mean")`` and is the standard way to
    score new points against a fixed reference sample using the same
    tie-averaging convention as the reference's own ranking.
    """
    reference_scores = np.asarray(reference_scores)
    less_count = np.searchsorted(reference_scores, test_scores, side="left")
    less_or_equal_count = np.searchsorted(reference_scores, test_scores, side="right")
    return (less_count + less_or_equal_count) / (2.0 * len(reference_scores))


def main():
    required = [
        DATA_PATH,
        RESULTS_DIR / "split_indices.npz",
        RESULTS_DIR / "statistical_baselines.json",
        RESULTS_DIR / "isolation_forest.joblib",
        RESULTS_DIR / "isolation_forest_config.json",
        RESULTS_DIR / "random_forest.joblib",
        RESULTS_DIR / "random_forest_config.json",
        RESULTS_DIR / "autoencoder_state.pt",
        RESULTS_DIR / "autoencoder_scaler.joblib",
        RESULTS_DIR / "autoencoder_config.json",
        RESULTS_DIR / "hybrid_rank_reference.npz",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Run the preceding notebooks first. Missing files:\n"
            + "\n".join(missing)
        )

    df = pd.read_csv(DATA_PATH)
    with np.load(RESULTS_DIR / "split_indices.npz") as split:
        test_idx = split["test_idx"]
    test_df = df.loc[test_idx].copy()
    y_test = test_df["Class"].to_numpy()

    with (RESULTS_DIR / "statistical_baselines.json").open(
        encoding="utf-8"
    ) as file:
        statistical = json.load(file)
    with (RESULTS_DIR / "isolation_forest_config.json").open(
        encoding="utf-8"
    ) as file:
        isolation_config = json.load(file)
    with (RESULTS_DIR / "random_forest_config.json").open(
        encoding="utf-8"
    ) as file:
        random_forest_config = json.load(file)
    with (RESULTS_DIR / "autoencoder_config.json").open(
        encoding="utf-8"
    ) as file:
        autoencoder_config = json.load(file)

    feature_cols = statistical["feature_cols"]
    if (
        isolation_config.get("feature_cols") != feature_cols
        or random_forest_config.get("feature_cols") != feature_cols
        or autoencoder_config.get("feature_cols") != feature_cols
    ):
        raise ValueError("Saved model feature lists do not match.")

    X_test = test_df[feature_cols]
    test_results = {}

    reference = statistical["reference_statistics"]
    train_mean = pd.Series(reference["mean"]).reindex(feature_cols)
    train_std = pd.Series(reference["std"]).reindex(feature_cols)
    q1 = pd.Series(reference["q1"]).reindex(feature_cols)
    q3 = pd.Series(reference["q3"]).reindex(feature_cols)
    if any(values.isna().any() for values in (train_mean, train_std, q1, q3)):
        raise ValueError("Saved statistical reference values are incomplete.")

    start = time.perf_counter()
    z_deviations = (X_test - train_mean).abs().div(train_std.replace(0, np.nan))
    z_flags = z_deviations.gt(3) | (train_std.eq(0) & X_test.ne(train_mean))
    z_scores = z_flags.fillna(False).mean(axis=1).to_numpy()
    z_seconds = time.perf_counter() - start
    test_results["z_score"] = evaluate_scores(
        y_test,
        z_scores,
        statistical["validation_results"]["z_score"]["threshold"],
        z_seconds,
    )

    start = time.perf_counter()
    iqr = q3 - q1
    iqr_flags = X_test.lt(q1 - 1.5 * iqr) | X_test.gt(q3 + 1.5 * iqr)
    iqr_scores = iqr_flags.mean(axis=1).to_numpy()
    iqr_seconds = time.perf_counter() - start
    test_results["iqr"] = evaluate_scores(
        y_test,
        iqr_scores,
        statistical["validation_results"]["iqr"]["threshold"],
        iqr_seconds,
    )

    isolation_forest = joblib.load(RESULTS_DIR / "isolation_forest.joblib")
    start = time.perf_counter()
    isolation_scores = -isolation_forest.decision_function(X_test)
    isolation_seconds = time.perf_counter() - start
    test_results["isolation_forest"] = evaluate_scores(
        y_test,
        isolation_scores,
        isolation_config["threshold"],
        isolation_seconds,
        training_seconds=isolation_config.get("training_seconds"),
    )

    random_forest = joblib.load(RESULTS_DIR / "random_forest.joblib")
    start = time.perf_counter()
    fraud_index = int(np.flatnonzero(random_forest.classes_ == 1)[0])
    random_forest_scores = random_forest.predict_proba(X_test)[:, fraud_index]
    random_forest_seconds = time.perf_counter() - start
    test_results["random_forest"] = evaluate_scores(
        y_test,
        random_forest_scores,
        random_forest_config["validation_metrics"]["threshold"],
        random_forest_seconds,
        training_seconds=random_forest_config["validation_metrics"].get("training_seconds"),
    )

    scaler = joblib.load(RESULTS_DIR / "autoencoder_scaler.joblib")
    X_test_scaled = scaler.transform(X_test).astype(np.float32)
    autoencoder = Autoencoder(len(feature_cols))
    autoencoder.load_state_dict(
        torch.load(
            RESULTS_DIR / "autoencoder_state.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    start = time.perf_counter()
    autoencoder_scores = reconstruction_scores(autoencoder, X_test_scaled)
    autoencoder_seconds = time.perf_counter() - start
    test_results["autoencoder"] = evaluate_scores(
        y_test,
        autoencoder_scores,
        autoencoder_config["validation_metrics"]["threshold"],
        autoencoder_seconds,
        training_seconds=autoencoder_config.get("training_seconds"),
    )

    with np.load(RESULTS_DIR / "hybrid_rank_reference.npz") as ranks:
        z_rank = percentile_from_reference(
            z_scores, ranks["z_score"]
        )
        iqr_rank = percentile_from_reference(
            iqr_scores, ranks["iqr"]
        )
        isolation_rank = percentile_from_reference(
            isolation_scores, ranks["isolation_forest"]
        )
        autoencoder_rank = percentile_from_reference(
            autoencoder_scores, ranks["autoencoder"]
        )

    start = time.perf_counter()
    hybrid_scores = np.mean(
        np.column_stack(
            [z_rank, iqr_rank, isolation_rank, autoencoder_rank]
        ),
        axis=1,
    )
    with (RESULTS_DIR / "validation_comparison.json").open(
        encoding="utf-8"
    ) as file:
        validation_comparison = json.load(file)
    hybrid_threshold = validation_comparison["validation_results"]["hybrid"]["threshold"]
    hybrid_seconds = time.perf_counter() - start
    test_results["hybrid"] = evaluate_scores(
        y_test,
        hybrid_scores,
        hybrid_threshold,
        hybrid_seconds,
    )

    json_path = RESULTS_DIR / "final_test_results.json"
    csv_path = RESULTS_DIR / "final_test_results.csv"
    np.savez_compressed(
        RESULTS_DIR / "final_test_scores.npz",
        y_true=y_test,
        z_score=z_scores,
        iqr=iqr_scores,
        isolation_forest=isolation_scores,
        random_forest=random_forest_scores,
        autoencoder=autoencoder_scores,
        hybrid=hybrid_scores,
    )
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "random_seed": SEED,
                "test_rows": int(len(test_df)),
                "test_fraud_cases": int(np.sum(y_test)),
                "threshold_source": "validation split",
                "methods": test_results,
            },
            file,
            indent=2,
        )
    pd.DataFrame(test_results).T.rename_axis("method").to_csv(csv_path)

    print(json.dumps(test_results, indent=2))
    print(f"Saved final test results to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()

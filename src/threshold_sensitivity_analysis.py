"""Threshold-sensitivity analysis on the already-frozen test scores.

Addresses the project proposal's RQ4 ("How does the choice of detection
threshold affect precision, recall, PR-AUC, and the number of false-positive
alerts?") and section 6.10's call for "comparisons of false-positive alerts
at selected operating thresholds".

This is a *post-hoc* analysis of the continuous test scores already produced
by ``evaluate_final_test.py`` (saved in ``results/final_test_scores.npz``). It
does not choose a new operating threshold or change any saved model/threshold
decision; it only shows how precision, recall, F1, and false-positive counts
would change at other threshold choices along the same precision-recall
curve, for context alongside the single frozen operating point already
reported in ``results/final_test_results.json``.

Run after ``evaluate_final_test.py``.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

# One supervised and one label-free method, chosen to contrast the strongest
# overall benchmark with the strongest method that does not use fraud labels
# for training.
METHODS_TO_SWEEP = ["random_forest", "iqr"]
TARGET_RECALLS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def sweep_thresholds(y_true, scores, target_recalls):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # precision_recall_curve returns precision/recall with one more entry than
    # thresholds (the last point has no corresponding threshold); drop it so
    # the three arrays align by threshold.
    precision, recall = precision[:-1], recall[:-1]

    rows = []
    for target_recall in target_recalls:
        # Among thresholds achieving at least the target recall, pick the one
        # with the highest threshold (fewest alerts), which maximizes
        # precision at that recall level.
        eligible = np.flatnonzero(recall >= target_recall)
        if len(eligible) == 0:
            continue
        best_index = eligible[np.argmax(thresholds[eligible])]
        threshold = float(thresholds[best_index])
        predictions = (scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()
        f1 = (
            2 * precision[best_index] * recall[best_index]
            / (precision[best_index] + recall[best_index] + 1e-12)
        )
        rows.append({
            "target_recall": target_recall,
            "threshold": threshold,
            "precision": float(precision[best_index]),
            "recall": float(recall[best_index]),
            "f1": float(f1),
            "flagged_transactions": int(tp + fp),
            "false_positives": int(fp),
            "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
            "true_positives": int(tp),
            "false_negatives": int(fn),
        })
    return pd.DataFrame(rows)


def main():
    scores_path = RESULTS_DIR / "final_test_scores.npz"
    results_path = RESULTS_DIR / "final_test_results.json"
    if not scores_path.exists() or not results_path.exists():
        raise FileNotFoundError(
            "Run src/evaluate_final_test.py before the threshold sweep."
        )

    with results_path.open(encoding="utf-8") as file:
        final_results = json.load(file)

    sweep_tables = {}
    with np.load(scores_path) as scores:
        y_true = scores["y_true"]
        for method in METHODS_TO_SWEEP:
            table = sweep_thresholds(y_true, scores[method], TARGET_RECALLS)
            table["method"] = method
            sweep_tables[method] = table

            frozen = final_results["methods"][method]
            print(f"\n{method}: threshold sweep (frozen operating point for reference)")
            print(
                f"  Frozen: threshold={frozen['threshold']:.6f} "
                f"precision={frozen['precision']:.3f} recall={frozen['recall']:.3f} "
                f"false_positives={frozen['false_positives']}"
            )
            print(table.drop(columns="method").to_string(index=False))

    combined = pd.concat(sweep_tables.values(), ignore_index=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "threshold_sensitivity.json"
    csv_path = RESULTS_DIR / "threshold_sensitivity.csv"
    combined.to_json(json_path, orient="records", indent=2)
    combined.to_csv(csv_path, index=False)

    plt.figure(figsize=(9, 6))
    for method, table in sweep_tables.items():
        plt.plot(
            table["recall"],
            table["false_positives"],
            marker="o",
            label=method,
        )
    plt.xlabel("Recall (fraud caught)")
    plt.ylabel("False positives (legitimate transactions flagged)")
    plt.yscale("log")
    plt.title("Test-set false-alert burden across threshold choices")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "threshold_sensitivity.png", dpi=180)
    plt.close()

    print(f"\nSaved threshold sensitivity tables to {json_path} and {csv_path}")
    print(f"Saved figure to {FIGURES_DIR / 'threshold_sensitivity.png'}")


if __name__ == "__main__":
    main()

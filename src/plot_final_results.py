import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


def main():
    results_path = RESULTS_DIR / "final_test_results.json"
    scores_path = RESULTS_DIR / "final_test_scores.npz"
    if not results_path.exists() or not scores_path.exists():
        raise FileNotFoundError(
            "Run src/evaluate_final_test.py before generating figures."
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with results_path.open(encoding="utf-8") as file:
        record = json.load(file)
    methods = record["methods"]

    with np.load(scores_path) as scores:
        y_true = scores["y_true"]
        names = [
            "z_score",
            "iqr",
            "isolation_forest",
            "random_forest",
            "autoencoder",
            "hybrid",
        ]

        plt.figure(figsize=(9, 6))
        for name in names:
            precision, recall, _ = precision_recall_curve(
                y_true, scores[name]
            )
            plt.plot(
                recall,
                precision,
                label=f"{name}: AP={methods[name]['average_precision']:.3f}",
            )
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curves on the Untouched Test Set")
        plt.legend(loc="lower left", fontsize=8)
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(
            FIGURES_DIR / "precision_recall_curves.png",
            dpi=180,
        )
        plt.close()

    metric_names = ["precision", "recall", "f1", "average_precision"]
    y_positions = np.arange(len(names))
    plt.figure(figsize=(10, 6))
    width = 0.18
    for offset, metric in enumerate(metric_names):
        values = [methods[name][metric] for name in names]
        plt.bar(
            y_positions + offset * width,
            values,
            width,
            label=metric,
        )
    plt.xticks(
        y_positions + width * 1.5,
        [name.replace("_", " ").title() for name in names],
        rotation=30,
        ha="right",
    )
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Final Test-Set Method Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "final_method_comparison.png",
        dpi=180,
    )
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for axis, name in zip(axes.flat, names):
        result = methods[name]
        matrix = np.array(
            [
                [result["true_negatives"], result["false_positives"]],
                [result["false_negatives"], result["true_positives"]],
            ]
        )
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(name.replace("_", " ").title())
        axis.set_xticks([0, 1], ["Legitimate", "Fraud"])
        axis.set_yticks([0, 1], ["Legitimate", "Fraud"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > matrix.max() / 2 else "black",
                )
        fig.colorbar(image, ax=axis, fraction=0.046)
    fig.suptitle("Final Test-Set Confusion Matrices")
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "confusion_matrices.png",
        dpi=180,
    )
    plt.close(fig)

    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

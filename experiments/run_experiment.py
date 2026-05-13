"""Run the complete reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow running this file directly from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import baseline_predict, baseline_score
from src.data_generator import generate_procurement_data
from src.evaluation import evaluate_predictions
from src.model import build_improved_model
from src.preprocessing import split_features_target
from src.visualization import plot_metric_comparison


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_procurement_data(n_rows=2500, random_state=42, output_path=output_dir / "synthetic_procurement.csv")
    split = split_features_target(df, test_size=0.30, random_state=42)

    base_scores = baseline_score(split.X_test)
    base_preds = baseline_predict(split.X_test)
    baseline_metrics = evaluate_predictions(split.y_test, base_preds, base_scores)
    baseline_metrics["method"] = "rule_baseline"

    model = build_improved_model(random_state=42)
    model.fit(split.X_train, split.y_train)
    model_scores = model.predict_proba(split.X_test)[:, 1]
    model_preds = (model_scores >= 0.50).astype(int)
    improved_metrics = evaluate_predictions(split.y_test, model_preds, model_scores)
    improved_metrics["method"] = "random_forest_model"

    metrics = pd.DataFrame([baseline_metrics, improved_metrics])[
        ["method", "accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]
    ]
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    plot_metric_comparison(metrics, output_dir / "metric_comparison.png")

    print("Experiment complete. Metrics:")
    print(metrics.to_string(index=False))
    print(f"\nOutputs written to: {output_dir}")


if __name__ == "__main__":
    main()

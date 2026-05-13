"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing baseline and improved model metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = metrics.set_index("method")[["precision", "recall", "f1", "roc_auc", "avg_precision"]]
    ax = plot_df.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_title("Procurement supply-risk screening: baseline vs improved model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

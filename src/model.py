"""Improved lightweight model for procurement supply-risk prediction."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_improved_model(random_state: int = 42) -> Pipeline:
    """Build a compact scikit-learn model.

    A random forest is used because it can capture non-linear interactions such
    as low competition combined with high complexity, while still running quickly
    on a laptop-sized synthetic dataset.
    """
    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("model", clf)])

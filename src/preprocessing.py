"""Preprocessing utilities for procurement risk modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "risk_event"
ID_COLS = ["contract_id"]
CATEGORICAL_COLS = ["category", "region", "procurement_method"]
NUMERIC_COLS = [
    "contract_value",
    "num_bidders",
    "supplier_past_contracts",
    "prior_delay_rate",
    "delivery_days",
    "budget_pressure",
    "supplier_market_share",
    "contract_complexity",
]


@dataclass(frozen=True)
class SplitData:
    """Container for a reproducible train/test split."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def build_preprocessor() -> ColumnTransformer:
    """Build a light preprocessing pipeline for mixed tabular features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )


def split_features_target(
    df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = 42,
) -> SplitData:
    """Split dataframe into train/test features and target."""
    missing = set([TARGET, *NUMERIC_COLS, *CATEGORICAL_COLS]) - set(df.columns)
    if missing:
        raise ValueError(f"Input dataframe is missing required columns: {sorted(missing)}")

    X = df.drop(columns=[TARGET, *[col for col in ID_COLS if col in df.columns]])
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return SplitData(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

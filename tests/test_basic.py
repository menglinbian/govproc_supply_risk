"""Basic tests for the research prototype."""

import pandas as pd

from src.baseline import baseline_predict, baseline_score
from src.data_generator import generate_procurement_data
from src.model import build_improved_model
from src.preprocessing import split_features_target


def test_data_generator_has_expected_columns():
    df = generate_procurement_data(n_rows=100, random_state=7)
    required = {
        "contract_id",
        "category",
        "region",
        "procurement_method",
        "contract_value",
        "num_bidders",
        "risk_event",
    }
    assert required.issubset(df.columns)
    assert len(df) == 100
    assert set(df["risk_event"].unique()).issubset({0, 1})


def test_baseline_outputs_binary_predictions():
    df = generate_procurement_data(n_rows=80, random_state=3)
    split = split_features_target(df)
    scores = baseline_score(split.X_test)
    preds = baseline_predict(split.X_test)
    assert len(scores) == len(split.y_test)
    assert len(preds) == len(split.y_test)
    assert set(pd.Series(preds).unique()).issubset({0, 1})


def test_model_fits_small_dataset():
    df = generate_procurement_data(n_rows=150, random_state=11)
    split = split_features_target(df)
    model = build_improved_model(random_state=11)
    model.fit(split.X_train, split.y_train)
    preds = model.predict(split.X_test)
    assert len(preds) == len(split.y_test)

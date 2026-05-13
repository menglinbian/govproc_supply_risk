"""Rule-based baseline for supplier delivery-risk screening."""

from __future__ import annotations

import numpy as np
import pandas as pd


def baseline_score(X: pd.DataFrame) -> np.ndarray:
    """Compute transparent heuristic risk scores in [0, 1].

    The rule approximates what a simple policy screen might do: flag contracts
    with high supplier delay history, single-source sourcing, low bidder count,
    high market share, high complexity, or long lead time.
    """
    score = np.zeros(len(X), dtype=float)
    score += 0.25 * (X["prior_delay_rate"].to_numpy() > 0.20)
    score += 0.18 * (X["procurement_method"].to_numpy() == "single source")
    score += 0.15 * (X["num_bidders"].to_numpy() <= 2)
    score += 0.14 * (X["supplier_market_share"].to_numpy() > 0.35)
    score += 0.14 * (X["contract_complexity"].to_numpy() > 0.65)
    score += 0.08 * (X["delivery_days"].to_numpy() > 100)
    score += 0.06 * (X["budget_pressure"].to_numpy() > 0.65)
    return np.clip(score, 0, 1)


def baseline_predict(X: pd.DataFrame, threshold: float = 0.35) -> np.ndarray:
    """Convert heuristic scores to binary predictions."""
    return (baseline_score(X) >= threshold).astype(int)

"""Synthetic data generator for government procurement supply-risk research.

The generator creates contract-level procurement records that mimic common
features in public procurement and supplier management: contract value,
competition intensity, supplier experience, delivery lead time, budget pressure,
region, category, and supplier concentration. The target is whether a contract
has a material delivery or quality problem.

The data are synthetic and should not be interpreted as describing any specific
agency, supplier, or jurisdiction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

CATEGORIES = ["IT services", "medical supplies", "construction", "office goods", "logistics"]
REGIONS = ["north", "south", "east", "west", "central"]
PROC_METHODS = ["open tender", "restricted tender", "single source", "framework agreement"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Return logistic transform."""
    return 1 / (1 + np.exp(-x))


def generate_procurement_data(
    n_rows: int = 2500,
    random_state: int = 42,
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate synthetic government procurement contract data.

    Parameters
    ----------
    n_rows:
        Number of contract records.
    random_state:
        Seed for reproducibility.
    output_path:
        Optional CSV path. Parent directories are created automatically.

    Returns
    -------
    pandas.DataFrame
        Synthetic contract-level dataset with a binary `risk_event` target.
    """
    rng = np.random.default_rng(random_state)

    category = rng.choice(CATEGORIES, size=n_rows, p=[0.22, 0.18, 0.22, 0.20, 0.18])
    region = rng.choice(REGIONS, size=n_rows)
    procurement_method = rng.choice(PROC_METHODS, size=n_rows, p=[0.56, 0.18, 0.10, 0.16])

    contract_value = rng.lognormal(mean=11.3, sigma=0.85, size=n_rows)
    num_bidders = np.clip(rng.poisson(lam=4.2, size=n_rows) + 1, 1, 16)
    supplier_past_contracts = rng.negative_binomial(n=4, p=0.38, size=n_rows)
    prior_delay_rate = np.clip(rng.beta(a=1.6, b=8.0, size=n_rows), 0, 0.85)
    delivery_days = np.clip(rng.normal(loc=75, scale=30, size=n_rows), 10, 220)
    budget_pressure = np.clip(rng.normal(loc=0.45, scale=0.18, size=n_rows), 0, 1)
    supplier_market_share = np.clip(rng.beta(a=2.2, b=7.0, size=n_rows), 0, 0.95)
    contract_complexity = np.clip(rng.normal(loc=0.50, scale=0.22, size=n_rows), 0, 1)

    # Structured risk pattern: non-competitive sourcing, supplier history,
    # complexity, low competition, and concentration raise risk. Experience and
    # open competition reduce risk. Category/method effects add domain texture.
    method_effect = pd.Series(procurement_method).map(
        {
            "open tender": -0.35,
            "restricted tender": 0.10,
            "single source": 0.55,
            "framework agreement": -0.10,
        }
    ).to_numpy()
    category_effect = pd.Series(category).map(
        {
            "IT services": 0.08,
            "medical supplies": 0.18,
            "construction": 0.25,
            "office goods": -0.18,
            "logistics": 0.10,
        }
    ).to_numpy()

    log_value = np.log1p(contract_value)
    score = (
        -2.15
        + 0.42 * prior_delay_rate * 5
        + 0.38 * contract_complexity * 2
        + 0.34 * budget_pressure * 2
        + 0.26 * supplier_market_share * 3
        + 0.20 * (delivery_days > 100)
        + 0.12 * (log_value - np.mean(log_value))
        - 0.13 * num_bidders
        - 0.035 * supplier_past_contracts
        + method_effect
        + category_effect
        + rng.normal(0, 0.25, size=n_rows)
    )
    risk_prob = sigmoid(score)
    risk_event = rng.binomial(1, risk_prob)

    df = pd.DataFrame(
        {
            "contract_id": [f"C{idx:05d}" for idx in range(n_rows)],
            "category": category,
            "region": region,
            "procurement_method": procurement_method,
            "contract_value": np.round(contract_value, 2),
            "num_bidders": num_bidders,
            "supplier_past_contracts": supplier_past_contracts,
            "prior_delay_rate": np.round(prior_delay_rate, 4),
            "delivery_days": np.round(delivery_days, 1),
            "budget_pressure": np.round(budget_pressure, 4),
            "supplier_market_share": np.round(supplier_market_share, 4),
            "contract_complexity": np.round(contract_complexity, 4),
            "risk_event": risk_event,
        }
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    generate_procurement_data(output_path="outputs/synthetic_procurement.csv")
    print("Wrote outputs/synthetic_procurement.csv")

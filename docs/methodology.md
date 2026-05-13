# Methodology

## Research question

Can a lightweight tabular machine-learning model improve early screening of supplier delivery or quality risk in government procurement contracts compared with a transparent rule-based baseline?

## Data design

The prototype generates synthetic contract-level procurement data. Each row represents one contract. Features are selected to reflect common procurement and supply-chain concepts:

- `procurement_method`: open tender, restricted tender, single source, or framework agreement.
- `num_bidders`: competition intensity.
- `supplier_past_contracts`: supplier experience with prior public contracts.
- `prior_delay_rate`: simplified supplier history signal.
- `delivery_days`: expected delivery lead time.
- `budget_pressure`: simplified proxy for fiscal or timeline pressure.
- `supplier_market_share`: simplified supplier concentration signal.
- `contract_complexity`: simplified operational complexity score.
- `category` and `region`: contextual controls.

The outcome, `risk_event`, is generated from a logistic risk process. Risk increases with high prior delay rate, high complexity, high budget pressure, high supplier concentration, single-source procurement, longer delivery lead times, and lower bidder counts. This structure is intentionally transparent so the experiment can be inspected and modified.

## Baseline method

The baseline is a rule-based screening method. It assigns a risk score using threshold indicators such as:

- prior delay rate above 20%;
- single-source procurement;
- two or fewer bidders;
- high supplier market share;
- high contract complexity;
- long delivery lead time;
- high budget pressure.

This baseline represents a simple analyst-defined screening policy. It is useful because it is interpretable and easy to audit.

## Improved method

The improved method is a random forest classifier. It uses the same information as the baseline but can learn non-linear relationships and interactions. For example, low bidder count may be more concerning when contract complexity and supplier concentration are also high.

The model remains lightweight and laptop-friendly:

- no deep learning frameworks;
- small synthetic dataset;
- limited tree depth;
- reproducible random seed;
- standard scikit-learn pipeline.

## Evaluation

The experiment uses a stratified train/test split. Metrics include:

- accuracy;
- precision;
- recall;
- F1 score;
- ROC-AUC;
- average precision.

Average precision is included because risk events are less common than normal contracts, making threshold-independent ranking quality important.

## Reproducibility

The full experiment can be reproduced with:

```bash
python experiments/run_experiment.py
```

The script creates synthetic data, trains the model, evaluates both methods, and writes results to `outputs/`.

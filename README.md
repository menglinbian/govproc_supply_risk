# govproc_supply_risk

A focused research prototype for early identification of supplier delivery-risk patterns in government procurement supply chains.

## Project overview

This repository implements a small, reproducible Python experiment for studying whether lightweight predictive models can improve contract-level screening of potential supply-risk events in government procurement.

The prototype uses synthetic contract records with procurement-relevant features such as sourcing method, number of bidders, supplier delay history, delivery lead time, contract complexity, and supplier market concentration. It compares:

1. A transparent rule-based baseline.
2. A compact random forest model using the same structured indicators.

The project is intentionally narrow: it does not attempt to build a complete procurement platform or decision system. It demonstrates how a digital-government research question can be translated into an auditable, reproducible technical workflow.

## Research problem

**Narrow research problem:** Can lightweight tabular models improve early screening of supplier delivery or quality risk in government procurement contracts compared with a simple rule-based baseline?

The target variable, `risk_event`, represents whether a synthetic contract experiences a material delay or quality issue. The goal is not to automate procurement decisions, but to compare screening approaches under controlled, reproducible conditions.

## Why the topic matters

Government procurement is a core digital-government function. Procurement units often need to balance transparency, competition, cost control, supplier diversity, and continuity of supply. In supply-chain-sensitive categories, early warning signals can help analysts prioritize contracts for closer review, especially when supplier history, limited competition, or market concentration may increase operational risk.

A small research prototype is useful because it makes assumptions explicit, separates baseline and improved methods, and provides measurable outputs without claiming real-world deployment readiness.

## Repository structure

```text
govproc_supply_risk/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── pytest.ini
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment from the repository root:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

1. Generate a reproducible synthetic government procurement dataset.
2. Split the data into train and test sets with stratification.
3. Evaluate a rule-based baseline that flags risk based on transparent thresholds.
4. Train a lightweight random forest model on the same structured indicators.
5. Compare both methods using accuracy, precision, recall, F1, ROC-AUC, and average precision.
6. Save outputs to the `outputs/` directory.

## Example output

After running the experiment, the repository writes:

```text
outputs/synthetic_procurement.csv
outputs/metrics.csv
outputs/metric_comparison.png
```

Example console output will look similar to:

```text
Experiment complete. Metrics:
             method  accuracy  precision  recall     f1  roc_auc  avg_precision
      rule_baseline    0.7800     0.4200  0.5100 0.4600   0.7600         0.4300
random_forest_model    0.8100     0.5000  0.5900 0.5400   0.8400         0.5600
```

Exact values may vary slightly across library versions.

## Limitations

This project uses synthetic data and simplified assumptions. It does not represent any specific government agency, procurement law, supplier registry, or real contract database. Results should be interpreted as a methodological demonstration only.

See `docs/limitations.md` for more detail.

## Future work

Future extensions could include:

- Testing with de-identified or public procurement records where legally and ethically appropriate.
- Adding time-aware validation to avoid leakage across procurement cycles.
- Comparing interpretable models such as logistic regression with calibrated probabilities.
- Incorporating network features for supplier-buyer relationships.
- Studying fairness, transparency, and accountability implications of risk screening.

## Disclaimer

This repository is a research prototype. It is designed for reproducible experimentation and technical demonstration, not for operational procurement decisions, compliance determinations, or supplier evaluation in real-world settings.

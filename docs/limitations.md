# Limitations

## Synthetic data

The dataset is synthetic. It does not describe real suppliers, agencies, contracts, regions, or procurement events. The data-generation process encodes plausible relationships for experimentation, but real procurement data may have different distributions, missingness patterns, legal constraints, and institutional context.

## Simplified risk definition

The target variable combines delivery and quality risk into a single binary outcome. Real procurement risk can include many distinct outcomes, such as late delivery, non-compliance, cost escalation, contract cancellation, quality disputes, or supplier insolvency.

## Limited feature scope

The prototype uses a small set of structured features. It does not include contract text, bid documents, supplier ownership networks, subcontractor relationships, complaint records, audit findings, macroeconomic shocks, or geopolitical supply-chain disruptions.

## No operational decision claim

The model should not be used for real supplier evaluation or procurement decisions. It is a research prototype for studying reproducible methodology, not a validated decision-support tool.

## Fairness and governance

Risk screening in public administration can create accountability and fairness concerns. A production-grade system would require policy review, stakeholder consultation, bias assessment, appeal mechanisms, documentation, and human oversight.

## Future work

Useful extensions include:

- validation on public or de-identified procurement datasets;
- time-based train/test splits;
- interpretable model comparisons;
- calibration analysis;
- sensitivity analysis for threshold-based policy rules;
- network analysis of supplier-buyer relationships;
- documentation templates for responsible public-sector model use.

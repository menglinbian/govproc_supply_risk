# Research Positioning

## Relation to the person's research or professional field

This prototype fits a background in digital government, government procurement, and supply chains. It focuses on a narrow technical question at the intersection of these areas: how structured procurement data can be used to identify early warning signals for supplier delivery or quality risk.

Digital government research often studies how public-sector processes can become more data-driven, transparent, and auditable. Government procurement is a strong setting for this type of work because procurement records often contain structured information about suppliers, competition, contract categories, contract value, and delivery conditions. Supply-chain research adds the concern that supplier concentration, delivery lead time, and operational complexity can affect continuity of public services.

## Practical relevance of the problem

Procurement teams may need to prioritize attention across many contracts. A transparent screening method can help define simple review rules, while a lightweight predictive model can test whether interactions among procurement indicators provide additional signal.

This project is practically relevant because it studies a concrete and bounded problem:

- contract-level risk screening;
- supplier delivery and quality risk;
- measurable comparison between a rule baseline and an improved model;
- reproducible experiment design.

The prototype avoids broad claims about replacing procurement judgment. Instead, it treats modeling as a research tool for evaluating whether data patterns are informative enough to justify further study.

## Technical implementation ability demonstrated

The repository demonstrates the ability to translate a public-administration research idea into a working technical artifact:

- synthetic data generation with domain-informed assumptions;
- modular preprocessing for mixed categorical and numeric data;
- transparent baseline method;
- improved scikit-learn model;
- evaluation with multiple classification metrics;
- visualization of method comparison;
- tests for core functionality;
- documentation of methodology, limitations, and research positioning.

This makes the project more than a simple demo while keeping it small enough to run on a normal laptop in a few minutes.

## Appropriate scope

The project is intentionally scoped as a research prototype. It does not claim to represent real procurement performance, does not make claims about public-sector adoption, and does not present itself as a complete operational system. Its value is in demonstrating a reproducible workflow for investigating one narrow research question.

# Final build summary

This project replaces the mixed earlier architecture with one official pipeline:

```text
app -> agent -> planner -> executor -> tool manager -> shared data manager -> tools
```

The core is not specialized for ecommerce or cancellation analysis. It uses semantic roles and general checks that can operate across ordinary tabular sales, HR, finance, healthcare and operations data.

Key protections include:

- identifiers are excluded from sums, averages, correlations and date parsing
- date parts are treated as dimensions
- row-level IDs and repeated business/entity IDs are reported separately
- failed loads stop the current plan
- cleaning is non-destructive by default and supports undo
- findings are ranked screening signals, not causal claims
- ML metrics come from actual holdout and cross-validation predictions
- Power BI output is labeled as preparation assets, not a generated `.pbix`

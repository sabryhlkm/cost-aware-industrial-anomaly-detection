# Held-out benchmark

Default scenario assumes 2% production defects and hypothetical costs in USD.

- Bottle: template / PatchCore AUROC 0.967 / 1.000, projected cost per product $1.327 / $0.305, false rejects 1 / 0 and escapes 4 / 2.
- Leather: template / PatchCore AUROC 0.635 / 1.000, projected cost per product $3.154 / $0.100, false rejects 2 / 0 and escapes 28 / 0.
- Metal Nut: template / PatchCore AUROC 0.602 / 1.000, projected cost per product $2.955 / $0.100, false rejects 0 / 0 and escapes 41 / 0.

The comparisons use thresholds selected separately on validation scores. See the paired confidence intervals before interpreting differences as stable estimates.

## Final review

The main score and selected threshold results are unchanged. The unconditional reject-all comparator now projects $9.90 per product in all categories.

For default PatchCore FPR, the 95% exact upper endpoints are 26.46% for Bottle (0/12), 24.71% for Metal Nut (0/13), and 17.65% for Leather (0/19). See [the exact intervals](exact_error_intervals.md) and [deployment feasibility](deployment_feasibility.md) for the new uncertainty and resource evidence. The paired bootstrap is retained.

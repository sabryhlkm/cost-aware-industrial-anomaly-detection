# Chapter evidence and claim traceability

| Chapter | Writable argument | Source to verify |
|---|---|---|
| 1. Problem formulation | An inspection threshold trades false rejects against escaped defects. Separate dataset error counts from production projections. | `docs/methods.md`, `inspection/ui/config.yml`, `results/thresholds.csv` |
| 2. Data and EDA | Three visual inspection settings share a normal-only training protocol. Compare controlled Bottle poses, Metal Nut rotation and Leather texture using representative images. | `dataset_statistics.csv`, `defect_sizes.csv`, `results/data/split_configuration.json`, composition and example panels |
| 3. Methods | Classical pixel-wise residuals and frozen CNN patch distances expose different sensitivities to appearance. Leather had a handcrafted texture candidate. | `inspection/models.py`, `results/*/baseline_selection.csv`, `results/fit.csv` |
| 4. Benchmark | Show image and pixel discrimination alongside threshold-dependent errors and projected costs. Compare the conventional and economic policies and describe uncertainty. | `test_economic_benchmark.csv`, `production_policy_comparison.csv`, `results/intervals.csv`, `results/experiments/` |
| 5. Implications | Quantify the added per-item cost the model could absorb. Explain the difference between a chart alarm and proof of a quality incident. Use failures to motivate lighting control and operator review. | `results/deployment.csv`, `results/sensitivity.csv`, `spc_summary.csv`, `results/failures.csv` |
| 6. Conclusion | Report category-specific performance under the stated assumptions. Propose prospectively sampled production data for threshold and chart validation. | `master_results.md`, `results/policies.csv`, `results/intervals.csv` |

## Demo preparation

Use 1.5 minutes for the inspection and cost setup, 2 minutes for methods, 2.5 minutes for live software, 1.5 minutes for results and trade-offs, and 0.5 minutes for managerial implications. During the demo, run one normal and one defective Bottle image, change the escape cost, and show the movement of the chosen threshold or policy. Explain why a low reject fraction can still conceal escapes. The team supplies speaking assignments and records their own video.

## Pipeline

```mermaid
flowchart TD
  A[MVTec AD] --> B[Validate and split by defect type]
  B --> C[Normal training images]
  C --> D[Fit classical template]
  C --> E[Build PatchCore memory bank]
  B --> F[Labeled validation images]
  D --> G[Score validation and freeze thresholds]
  E --> G
  F --> G
  B --> H[Held-out images]
  H --> I[Measure errors and localization]
  G --> I
  I --> J[Project costs and simulate process control]
```

## Final review evidence

- Chapter 4. Add `exact_error_intervals.md` alongside the paired bootstrap. Cite `results/review/reference_policy_corrections.csv` for unconditional reference policy behavior. Main AUROC, thresholds and classification decisions are unchanged.
- Chapters 4 and 5. Use `computational_comparison.csv` for measured persistent state, artifact sizes, memory and timing. Explain the distinction between checkpoint size and instantiated parameter size. Use `results/resources/cadence_feasibility.csv` to compare service rates with production cadence hypotheses.
- Chapter 5. Use `results/review/spc_calibration_comparison.csv` to distinguish validation/test calibration mismatch from an idealized matched baseline. The stable chart can alarm frequently when the reference rates differ even when process prevalence is constant.

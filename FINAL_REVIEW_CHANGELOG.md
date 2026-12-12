# Final review changelog

## Decision policy and uncertainty

The explicit reject-all reference now uses negative infinity. Accept-all uses positive infinity. Both are separately labeled in the sweep. Three held-out reference rows changed under the default production assumptions.

| Category and model | Old → corrected false positives | Old → corrected false negatives | Old → corrected cost per product |
|---|---:|---:|---:|
| Bottle PatchCore | 11 → 12 | 0 → 0 | $9.0833 → $9.9000 |
| Leather classical | 19 → 19 | 1 → 0 | $9.9722 → $9.9000 |
| Leather PatchCore | 17 → 19 | 0 → 0 | $8.8684 → $9.9000 |

The old reference accepted items scoring below the minimum validation score. Validation metrics and other held-out reference decisions are unchanged. Main model scores, selected F1 and economic thresholds, and experimental conclusions are unchanged. Dataset splits, fits, maps, primary predictions, original runtime records, sensitivity and bootstrap outputs are preserved.

Added 24 exact Clopper–Pearson FPR/FNR intervals and reported their sample counts. At the default PatchCore threshold, the upper FPR endpoints are 26.46% (0/12 Bottle), 24.71% (0/13 Metal Nut), and 17.65% (0/19 Leather). The original paired bootstrap is retained. The economic envelope combines the corners of marginal intervals for illustration and has no joint 95% coverage claim.

## Deployment measurements

Nine isolated batch-1 cases benchmark the classical CPU baseline, PatchCore CPU and PatchCore GPU across all three categories. The loaded WideResNet50-2 feature extractor contains 24,862,528 parameters, all frozen. The full checkpoint is 263.06 MiB on disk. Category PatchCore persistent state is 104.60–106.25 MiB including the loaded backbone, preprocessing, bank, and other persistent tensors. The classical state is 1,204,248 bytes per category.

PatchCore throughput was 15.9–19.2 products/s on CPU and 43.0–75.6 products/s on GPU. At 30 products/s all GPU cases met both mean-throughput and P95 latency criteria on this workstation. At 60 products/s Bottle and Metal Nut met both with limited Bottle headroom. Leather met both criteria at 30 products/s. CPU PatchCore and GPU PatchCore made identical F1 and economic decisions across 192 held-out images. The maximum observed absolute raw score difference was 0.09419. No separate device thresholds were calibrated.

Peak host RSS includes framework and native allocations. GPU telemetry separates CUDA allocator allocated and reserved peaks. Process-level NVML memory, simultaneous multi-category peak memory, production I/O costs and other hardware were not measured. Model size numbers separate serialized disk files from persistent state and runtime peak memory. The CPU-only classical benchmark imports the unchanged classical implementation directly to avoid loading PyTorch solely for measurement.

## SPC and validation

The original mismatch simulation remains. The matched simulation uses idealized known holdout-derived error rates under fixed thresholds to construct its reference limits and draw independent monitoring batches. It separates calibration effects from changes in simulated prevalence. It does not establish a production control policy.

Fourteen automated tests passed, including the exact interval boundaries, unconditional decisions, and shared tensor-storage accounting. The Streamlit live inference check passed. The original trained artifacts and predictions were reused. The archive integrity and output provenance were separately validated.

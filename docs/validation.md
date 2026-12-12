# Validation record

| Check | Result |
|---|---|
| Dataset structure | Official training and test counts checked by defect class for Bottle, Metal Nut and Leather. Image pixel hashes checked for duplicate images within each category. |
| Split protocol | Normal-only official training, deterministic 40/60 validation and holdout split by defect type, and paired scoring on identical holdout IDs. |
| Automated tests | Eight passed. Tests cover cost endpoints, tied scores, mask and split validation, artifact reload, validation-only threshold selection and control limits. |
| Live demo | Streamlit tests clicked the live inference button and checked both decisions. Headless Chrome exercised the live app and captured the three demo tabs. |
| Fresh environment | Created a separate virtual environment from the lockfile and refit both models for all three categories. Every validation and test image score matched the original run. See `docs/report_materials/clean_environment_comparison.csv`. |
| Package | The build checks ZIP CRCs and the allowlisted entry set and saves SHA-256s for model artifacts and key tables. |
| Git | Local commits only. No remote was configured. |

## Scope and limits

Resolution, coreset and image stress comparisons are scoped to Bottle. The size and coreset configurations report image and pixel metrics, small-defect recall, policy errors and runtime. The three-category primary experiment includes localization. Bootstrap intervals condition on the fixed calibration and may degenerate when the holdout contains zero errors. Production cost inputs and SPC trajectories are illustrative simulations. The repository includes qualified academic conclusions and evidence for the group report and video.

## Final review checks

Fourteen tests passed with the GPU hidden, and the same setup verified Streamlit live inference. All nine isolated resource runs completed. CPU and GPU returned the same decisions on all 192 held-out images under both fixed thresholds. The original predictions, maps, splits, paired bootstrap, sensitivity results, runtime results and fitted artifacts remained byte-identical. Updated comparison tables and figures use the corrected unconditional references and preserve the original selected policies and primary metrics.

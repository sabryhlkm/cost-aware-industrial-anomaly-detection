# Experimental methods

## Dataset and evaluation

Use official normal training images only for model fitting. Split each official test defect stratum, including good, using a seed-42 NumPy permutation and round 40% to the nearest integer. Use the remaining images as held-out test. Both models use the same samples and 224 × 224 RGB images. Masks use nearest-neighbor resizing. Validate per-class counts, original pixel dimensions, sample uniqueness and mask correspondence. This custom protocol uses some official test images for validation, so scores are not directly comparable with published full-test benchmarks.

## Classical template and PatchCore

The classical system fits a per-location population mean and standard deviation without defective images. Its map is the channel-mean absolute residual divided by the floored standard deviation. Gaussian smoothing is optional. The image score averages the highest-scoring fraction of pixels. For Leather, the validation grid also includes local intensity and absolute high-pass residual channels. The sole selection metric is validation image AUROC. The category-specific selections and entire grids are in the artifact and selection tables.

PatchCore uses the frozen ImageNet-pretrained timm WideResNet50-2 backbone with layer2 and layer3. Anomalib pools intermediate features, concatenates them after spatial matching and stores a greedy coreset of normal patch embeddings. Each embedding has 1,536 components. Inference computes nearest-neighbor patch distances, uses a nine-neighbor reweighting for the image score, and interpolates and smooths patch distances for the anomaly map. The baseline uses pixel values in [0,1]. PatchCore additionally uses ImageNet mean and standard deviation normalization. No gradient updates are used. Use 1% for the main experiment to keep inference artifacts portable and treat other fractions and resolutions as separate Bottle experiments.

Timing excludes startup and model load. The primary latency includes image decode, resize, scoring and map transfer. Scoring is synchronized through host transfer on CUDA. It compares a CPU baseline and GPU PatchCore on the same host. Bottle stress timings measure model calls with images already loaded. Comparisons apply to this workstation and experiment configuration.

## Metrics and policy

Average precision is scikit-learn's recall-weighted average precision. Pixel AUROC and AP pool all pixels and use raw maps. AUPRO assigns each connected defective region equal weight, using eight-connectivity. It integrates region overlap over FPR 0 to 0.3 and divides by 0.3. Map colors in qualitative displays are scaled per image. Validation threshold sweeps enumerate unique scores and an accept-all endpoint. A score equal to the threshold triggers rejection. Ties prefer lower false-positive rate, then lower false-negative rate, then the higher threshold. Paired 500-replicate percentile bootstrap resamples within test labels and holds thresholds fixed. With no observed errors of one type, a bootstrap interval can collapse to zero. Zero observed errors in a small holdout should not be interpreted as a zero production error rate.

## Quality economics and process control

Production projections use the conditional false-reject and escape rates and explicitly assumed prevalence, separate from the observed dataset cost. The default cost matrix is TN $0, FP $10, TP $5 and FN $200, with 2% prevalence and 10,000 products. These are hypothetical USD scenarios. The scenario grid compares recalibration using validation labels with the original deployed threshold. Deployment scenarios include incremental unit costs and fixed investment. Break-even is fixed investment divided by positive per-unit net savings.

Simulated batches contain 200 units. The reject-fraction chart uses a three-sigma binomial band with nominal reject probability estimated from validation and default production prevalence. Replicates draw defects and conditional rejects using held-out error rates. Change starts at batch 20 for abrupt and gradual cases. A reject-rate excursion can reflect defect prevalence, nuisance appearance changes, or detector instability. Investigate against sampled human inspection before changing the acceptance rule. The simulation assumes independent items, known scenarios and constant conditional error rates. Empirical calibration from a larger stable production series and separate checks for escape rates are required before operational use.

## Sources

- Bergmann et al., MVTec AD, CVPR 2019. https://www.mvtec.com/company/research/datasets/mvtec-ad
- Roth et al., Towards Total Recall in Industrial Anomaly Detection, CVPR 2022. https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html
- Anomalib 2.2.0 PatchCore API. https://anomalib.readthedocs.io/en/v2.2.0/markdown/guides/reference/models/image/patchcore.html
- Pretrained weights. https://huggingface.co/timm/wide_resnet50_2.racm_in1k

## Final review methods

The sweep includes negative infinity as an unconditional reject decision and positive infinity as an unconditional accept decision for finite anomaly scores. Both endpoints are labeled separately from finite thresholds. At the minimum validation score, the decision pattern is identical to unconditional rejection on validation. The tie rule still favors the higher threshold in that case. The only published metric changes are attributable to the explicit reject-all reference correction. The old and new results are in `results/review/reference_policy_corrections.csv`.

Exact two-sided 95% Clopper–Pearson intervals use the observed false positives out of normal held-out images and false negatives out of defective held-out images. They condition on the selected threshold and do not estimate calibration or domain-shift uncertainty. The two error rates are estimated from separate labeled sets. The paired stratified bootstrap remains the paired comparison of models on identical samples. It can give degenerate bounds when every resampled observation has the same outcome.

The illustrative economic envelope evaluates expected cost at all four corners of the two marginal exact intervals using the default costs and prevalence. Its minimum and maximum describe the sensitivity of projected costs to those marginal bounds. There is no joint 95% coverage claim, and the envelope excludes prevalence and cost uncertainty.

The SPC supplement repeats the same simulated batches and monitoring design with two reference calibrations. The original uses validation error rates for control limits and held-out rates for the data-generating process. The idealized matched chart uses the held-out error rates as known simulation parameters for both. Its monitoring sequence is generated independently of the analytic reference limits. It is a controlled simulation of calibration, with thresholds unchanged. A rejection fraction includes both true rejects and false rejects and is not an estimate of true prevalence alone.

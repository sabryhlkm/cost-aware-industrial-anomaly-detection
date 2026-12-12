# Data attribution and derived artifacts

The source is MVTec AD by MVTec Software GmbH, associated with Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger, *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. See the [official dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and [original license](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The three serialized classical templates and PatchCore banks combine resized normal training examples into aggregate pixel statistics or subsampled feature vectors. The submission includes those fitted numerical adaptations under CC BY-NC-SA 4.0 for noncommercial reuse, keeping the original attribution and license. These terms apply to the data-derived artifacts. They do not relabel any third-party code or weight license.

The separately downloaded ImageNet WideResNet50-2 checkpoint comes from the [timm model card](https://huggingface.co/timm/wide_resnet50_2.racm_in1k), which lists Apache 2.0. The launcher and app let the pinned timm release retrieve it from its original distribution and cache it locally. The checkpoint is excluded from the ZIP.

The submission also excludes original images, packaged datasets, ground-truth arrays, anomaly-map dumps, example and failure panels, template visualizations, and demo screenshots. To regenerate image evidence privately, import the official dataset and follow **Full experimental reproduction** in the README. Add `--include-image-evidence` when generating the report figures. Numeric evidence and the original held-out scientific conclusions are retained.

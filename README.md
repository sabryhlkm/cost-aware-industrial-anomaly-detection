# Group 16 · Cost-Aware Industrial Anomaly Detection

## Quick start

**Requirements** · 64-bit Python 3.12, internet access on first use, and available disk space for the selected dataset categories and local environment. Allow 4 GB of free space for first-time CPU installation, plus the dataset. See [measured storage](docs/storage.md).

### 1. Get the project

Clone the repository or download the code ZIP from the [v1.0.1 release](https://github.com/sabryhlkm/cost-aware-industrial-anomaly-detection/releases/tag/v1.0.1).

```bash
git clone https://github.com/sabryhlkm/cost-aware-industrial-anomaly-detection.git
cd cost-aware-industrial-anomaly-detection
```

### 2. Add the dataset

Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract any desired categories into `Dataset/`. Bottle, Metal Nut and Leather use the bundled fits and are ready as soon as their matching files are present.

```text
Dataset/
  bottle/
    train/good/
    test/good/
    test/broken_large/
    ground_truth/broken_large/
  metal_nut/
  leather/
```

An extra archive folder such as `Dataset/mvtec_anomaly_detection/` is supported. The app discovers valid categories automatically.

### 3. Run the program

**Windows**

```powershell
py group16_program.py
```

If your Python installation provides `python` instead of `py`, use `python group16_program.py`.

**Linux or macOS**

```bash
python3 group16_program.py
```

First launch installs packages in an isolated environment. The first PatchCore inspection or preparation downloads its ImageNet-pretrained backbone. Both are cached locally. Dataset downloads are manual.

### 4. Open the application

Open [localhost:8501](http://localhost:8501) if the browser does not open automatically. Press Ctrl+C in the launcher terminal to stop it.

CPU is the default. For compatible NVIDIA acceleration on Linux or Windows, set `RUN_ON_GPU = True` at the top of `group16_program.py`. A separate CUDA 12.8 environment is used, with a warning and CPU fallback if the GPU check fails. `PORT` and `DATASET_DIRECTORY` can be changed in the same place. See the [validation record](docs/submission_validation.md) for tested platforms.

## Project overview and original results

The app compares a classical appearance template with PatchCore. It has live anomaly maps, validation-selected decisions, projected quality economics and simulated statistical process control. The [original benchmark](docs/report_materials/master_results.md) and [exact error intervals](docs/report_materials/exact_error_intervals.md) preserve the submitted findings for Bottle, Metal Nut and Leather.

## Additional categories

Use the original MVTec AD layout with PNG training images in `train/good`, normal and defective test images in `test/<class>`, and one corresponding `ground_truth/<defect>/<image>_mask.png` for each defect. The selector shows only structurally valid local categories. Preparation also checks image readability, duplicates, mask alignment and sufficient per-class sample counts for validation and holdout evaluation.

For any additional category, select it and click **Prepare category**. The program trains both models on normal images, creates the same deterministic validation and holdout split, evaluates each model, and enables the economics and SPC views. Prepared results are stored in `.runtime/prepared` and labeled separately from the academic benchmark. A content and configuration check prevents reuse of incompatible results.

## Manual setup and troubleshooting

If setup fails, check your Python version, internet connection and disk space, then rerun the launcher. On Linux and Windows install CPU PyTorch from its CPU index before the remaining requirements. On Apple Silicon, use the default PyPI wheels in both steps. macOS was not tested and the pinned PyTorch build is intended for Apple Silicon rather than Intel Macs.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run inspection/ui/app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

On Windows use `py -m venv .venv` and substitute `.venv\Scripts\python.exe` for each environment Python command. If another application owns port 8501, change `PORT` in the launcher.

## Full experimental reproduction

The original experiment runner and fixed academic category list remain available. Install the research and test extras with `.venv/bin/python -m pip install -r research/requirements-dev.txt`, then direct outputs to a separate folder. For the original Linux/CUDA setup, the recorded dependency versions are in `research/requirements-research.txt`.

```bash
.venv/bin/python -m research.run_experiment --data-root Dataset --output .runtime/reproduction --device cpu
.venv/bin/python -m research.analyze --output .runtime/reproduction
.venv/bin/python -m research.evidence --results .runtime/reproduction --report .runtime/reproduction-report --data-root Dataset --include-image-evidence
```

Pass the actual inner dataset directory to the research CLI if the archive has a wrapper folder. To reproduce close-to-original scores, use the original CUDA setup. CPU and CUDA can differ slightly on raw scores, as documented in the [resource evidence](docs/resource_benchmark.md).

## Architecture

`group16_program.py` handles setup and launch. `inspection/ui/app.py` handles the UI. `inspection/` contains dataset discovery, model inference, artifact management and decision economics. `research.run_experiment` and `research.analyze` reproduce the academic evaluation. `results/` retains numeric evidence and the three fitted model pairs.

## Dataset licensing and scientific limitations

The dataset is by MVTec Software GmbH and is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The distributable numeric templates and banks are marked as noncommercial, share-alike adaptations. The archive excludes original images, ground-truth rasters, derived image panels, map arrays, and screenshots. See [attribution and regeneration](docs/data_attribution.md) and the [pretrained model card](https://huggingface.co/timm/wide_resnet50_2.racm_in1k).

The study uses small labeled holdouts, illustrative cost inputs and simulated SPC. Its decisions are threshold-based and its raw scores are not calibrated probabilities. See [methods](docs/methods.md) for the experimental protocol and limitations.

## References and software credits

- Paul Bergmann et al., [MVTec AD](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html), CVPR 2019.
- Karsten Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html), CVPR 2022.
- The implementation uses [Anomalib](https://github.com/open-edge-platform/anomalib), [PyTorch](https://pytorch.org/), [timm](https://github.com/huggingface/pytorch-image-models), [OpenCV](https://opencv.org/), and [Streamlit](https://streamlit.io/). Third-party projects retain their own terms.

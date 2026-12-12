"""Bottle trade-offs with separately calibrated configurations and fixed-policy perturbations."""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from inspection.data import decode, read_mask, resize_rgb
from inspection.evaluation import localization
from inspection.economics import choose, evaluate, sweep
from inspection.models import PatchCore, Template

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/"results/bottle"


def score(model, images):
    model(images[0])
    times, scores, maps = [], [], []
    for image in images:
        start = time.perf_counter()
        prediction, anomaly = model(image)
        scores.append(prediction)
        maps.append(anomaly)
        times.append(time.perf_counter()-start)
    return np.array(scores), 1000*np.median(times), np.array(maps)


def stress():
    config = yaml.safe_load((ROOT/"inspection/ui/config.yml").read_text())
    cost = config["cost"]
    manifest = pd.read_csv(RESULT/"manifest.csv")
    root = ROOT/"data/mvtec"
    groups = {split: manifest[manifest.split==split] for split in ("train","validation","test")}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    variations = [(224,.005), (224,.01), (224,.025), (160,.01), (256,.01)]
    records = []
    for size, ratio in variations:
        torch.manual_seed(config["seed"])
        np.random.seed(config["seed"])
        images = {split: [resize_rgb(decode(root/p), size) for p in frame.image] for split, frame in groups.items()}
        model = PatchCore(config, device)
        start = time.perf_counter()
        if (size,ratio)==(224,.01):
            import json
            model.load(RESULT/"memory_bank.pt")
            stats = json.loads((RESULT/"patchcore_fit.json").read_text())
        else:
            stats = model.fit(images["train"], config["fit_batch_size"], ratio)
            stats["seconds"] = time.perf_counter()-start
        val_scores, _, _ = score(model, images["validation"])
        threshold = choose(sweep(groups["validation"].label, val_scores, cost), "economic").threshold
        test_scores, latency, maps = score(model, images["test"])
        y = groups["test"].label
        scratch = ROOT/".runtime"/"tmp"/"ablation_maps.npz"
        masks = [read_mask(root, row, size) for row in groups["test"].fillna("").itertuples(index=False)]
        np.savez(scratch, maps=maps, masks=masks)
        pixel_metrics = localization(scratch)
        scratch.unlink()
        test = groups["test"]
        median_size = test.loc[test.label==1, "defect_pixel_fraction"].median()
        small = (test.label==1) & (test.defect_pixel_fraction<=median_size)
        small_recall = np.mean(test_scores[small] >= threshold)
        records.append(dict(image_size=size, ratio=ratio, threshold=threshold, auroc=roc_auc_score(y,test_scores),
                            median_model_ms=latency, small_defect_recall=small_recall, **pixel_metrics, **stats, **evaluate(y,test_scores>=threshold,cost)))
        print(f"Completed size {size} ratio {ratio}", flush=True)
    directory = ROOT/"results/experiments"
    directory.mkdir(exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(directory/"patchcore_tradeoffs.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(layout="constrained")
    for row in table.itertuples():
        ax.scatter(row.median_model_ms, row.auroc)
        ax.annotate(f"{row.image_size}px, {row.ratio:.1%}", (row.median_model_ms,row.auroc), xytext=(3,4),
                    textcoords="offset points", fontsize=8)
    ax.set(xlabel="Median model latency (ms)", ylabel="Held-out image AUROC", title="Bottle PatchCore trade-offs")
    fig.savefig(ROOT/"results/figures/bottle_patchcore_tradeoffs.png", dpi=180)
    plt.close(fig)
    rng = np.random.default_rng(42)
    base = [resize_rgb(decode(root/p), config["image_size"]) for p in groups["test"].image]
    transformed = {
        "clean": base,
        "brightness_plus_30": [np.clip(im.astype(float)+30,0,255).astype("uint8") for im in base],
        "gaussian_noise_sd12": [np.clip(im.astype(float)+rng.normal(0,12,im.shape),0,255).astype("uint8") for im in base],
        "rotation_5_degrees": [cv2.warpAffine(im, cv2.getRotationMatrix2D((112,112),5,1),(224,224),
                                             borderMode=cv2.BORDER_REFLECT_101) for im in base],
        "gaussian_blur_sigma2": [cv2.GaussianBlur(im,(0,0),2) for im in base],
    }
    models = {"baseline": Template.load(RESULT/"template.npz"),
              "patchcore": PatchCore(config,device).load(RESULT/"memory_bank.pt")}
    records = []
    for name, model in models.items():
        val = pd.read_csv(RESULT/f"{name}_validation.csv")
        threshold = choose(sweep(val.label,val.score,cost),"economic").threshold
        for variation, images in transformed.items():
            scores, latency, _ = score(model, images)
            y = groups["test"].label
            records.append(dict(model=name, variation=variation, threshold=threshold, median_model_ms=latency,
                                auroc=roc_auc_score(y,scores), **evaluate(y,scores>=threshold,cost)))
    pd.DataFrame(records).to_csv(directory/"robustness.csv", index=False)


if __name__ == "__main__":
    stress()

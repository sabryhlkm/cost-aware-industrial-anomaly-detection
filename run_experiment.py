"""Fit on normal training data, calibrate on validation, and score held-out images."""
import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from inspection.data import COUNTS, build_manifest, decode, read_mask, resize_rgb
from inspection.models import PatchCore, Template, template_features

ROOT = Path(__file__).resolve().parent


def experiment(root, output, category, config, device, rebuild, *, manifest=None, progress=None):
    notify = progress or (lambda message: None)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    size = config["image_size"]
    target = output / category
    target.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        manifest = build_manifest(root, category, seed, config["validation_fraction"])
    fingerprint = {"model": {key: value for key, value in config.items() if key != "cost"},
                   "images": manifest.pixel_sha256.tolist(), "device": device}
    provenance = target/"fit_inputs.json"
    if provenance.exists() and json.loads(provenance.read_text()) != fingerprint and not rebuild:
        raise ValueError(f"Fitted inputs changed for {category}; use --rebuild or a new --output")
    if not provenance.exists() or rebuild:
        provenance.write_text(json.dumps(fingerprint, indent=2))
    manifest.to_csv(target / "manifest.csv", index=False)
    fit_rows = manifest[manifest.split == "train"]
    val_rows = manifest[manifest.split == "validation"]
    images = [resize_rgb(decode(root / p), size) for p in fit_rows.image]
    val_images = [resize_rgb(decode(root / p), size) for p in val_rows.image]
    timings = []
    models = {}
    if rebuild or not (target / "template.npz").exists():
        notify("Fitting the classical template")
        start = time.perf_counter()
        trials = []
        modes = ("rgb", "texture") if category == "leather" else ("rgb",)
        for mode in modes:
            features = np.stack([template_features(image, mode) for image in images])
            mean, std = features.mean(0), features.std(0)
            del features
            for floor in (.015, .04):
                for smoothing in (0, 1.5):
                    for top in (.01, .05):
                        model = Template(mean, std, mode, floor, smoothing, top)
                        auc = roc_auc_score(val_rows.label, [model(im)[0] for im in val_images])
                        trials.append((auc, model))
        pd.DataFrame([dict(auroc=a, mode=m.mode, floor=m.floor, smoothing=m.smoothing, top=m.top)
                      for a, m in trials]).to_csv(target / "baseline_selection.csv", index=False)
        models["baseline"] = max(trials, key=lambda row: row[0])[1]
        models["baseline"].save(target / "template.npz")
        (target / "baseline_fit.json").write_text(json.dumps({"seconds": time.perf_counter()-start,
                                                               "train_images": len(images)}))
    else:
        models["baseline"] = Template.load(target / "template.npz")

    notify("Loading the pretrained PatchCore backbone")
    patchcore = PatchCore(config, device)
    bank_path = target / "memory_bank.pt"
    if rebuild or not bank_path.exists():
        notify("Building the PatchCore memory bank")
        print(f"{category}: fitting PatchCore", flush=True)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stats = patchcore.fit(images, config["fit_batch_size"], config["coreset_ratio"])
        if device == "cuda":
            torch.cuda.synchronize()
            stats["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
        stats.update(seconds=time.perf_counter()-start, train_images=len(images))
        patchcore.save(bank_path)
        (target / "patchcore_fit.json").write_text(json.dumps(stats, indent=2))
    else:
        patchcore.load(bank_path)
    models["patchcore"] = patchcore

    for model_name, model in models.items():
        notify(f"Scoring validation and held-out images with {model_name}")
        print(f"{category}: scoring {model_name}", flush=True)
        for _ in range(5):
            model(images[0])
        files = []
        for split in ("validation", "test"):
            records, maps, masks = [], [], []
            for row in manifest[manifest.split == split].itertuples(index=False):
                start = time.perf_counter()
                image = resize_rgb(decode(root / row.image), size)
                score, anomaly = model(image)
                elapsed = time.perf_counter() - start
                maps.append(anomaly)
                masks.append(read_mask(root, row, size))
                records.append(dict(category=category, model=model_name, split=split, sample_id=row.sample_id,
                                    label=row.label, defect=row.defect, score=score, seconds=elapsed))
            frame = pd.DataFrame(records)
            frame.to_csv(target / f"{model_name}_{split}.csv", index=False)
            np.savez_compressed(target / f"{model_name}_{split}_maps.npz", maps=np.array(maps),
                                masks=np.array(masks), ids=frame.sample_id.to_numpy(dtype=str))
            files.append(frame)
        seconds = files[-1].seconds
        info = json.loads((target / f"{model_name}_fit.json").read_text())
        artifact = bank_path if model_name == "patchcore" else target / "template.npz"
        timings.append(dict(model=model_name, fit_seconds=info["seconds"], median_ms=1000*seconds.median(),
                            mean_ms=1000*seconds.mean(), p95_ms=1000*seconds.quantile(.95),
                            images_per_second=1/seconds.mean(), artifact_bytes=artifact.stat().st_size,
                            test_timing_count=len(seconds), device=device if model_name == "patchcore" else "cpu"))
    pd.DataFrame(timings).to_csv(target / "runtime.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/mvtec")
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--config", type=Path, default=ROOT/"config.yml")
    parser.add_argument("--categories", nargs="+", choices=COUNTS, default=list(COUNTS))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = "cpu" if device == "auto" else device
    output = args.output
    (output/"metadata").mkdir(parents=True, exist_ok=True)
    metadata = dict(os=platform.system(), distribution=platform.freedesktop_os_release().get("PRETTY_NAME"),
                    python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    device=device, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                    threads=torch.get_num_threads(), config=config)
    if device == "cuda":
        metadata["vram_bytes"] = torch.cuda.get_device_properties(0).total_memory
    metadata["ram_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    (output/"metadata/environment.json").write_text(json.dumps(metadata, indent=2))
    for category in args.categories:
        experiment(args.data_root, output, category, config, device, args.rebuild)
        print(f"{category}: scoring complete", flush=True)
    data = output/"data"
    data.mkdir(exist_ok=True)
    manifest = pd.concat(pd.read_csv(output/c/"manifest.csv") for c in COUNTS if (output/c/"manifest.csv").exists())
    manifest.to_csv(data/"split_manifest.csv", index=False)
    manifest.groupby(["category", "split", "defect"]).size().rename("count").to_csv(data/"split_summary.csv")
    (data/"split_configuration.json").write_text(json.dumps({"seed": config["seed"], "validation_fraction":
        config["validation_fraction"], "strata": ["category", "defect"], "normal_training": "official"}, indent=2))


if __name__ == "__main__":
    main()

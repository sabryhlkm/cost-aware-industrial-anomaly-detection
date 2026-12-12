"""Reproduce the original academic experiments."""
import argparse
import json
import os
from pathlib import Path
import platform

import pandas as pd
import torch
import yaml

from inspection.data import COUNTS
from inspection.experiment import experiment
from inspection.ui import CONFIG_PATH

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/mvtec")
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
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

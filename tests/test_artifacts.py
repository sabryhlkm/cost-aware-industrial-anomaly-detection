from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from inspection.data import COUNTS, build_manifest, decode, discover_categories, resize_rgb
from inspection.models import PatchCore, Template

DATA = discover_categories(Path("data/mvtec")) | discover_categories(Path("Dataset"))
CONFIG = yaml.safe_load(Path("inspection/ui/config.yml").read_text())


@pytest.mark.parametrize("category", COUNTS)
def test_manifest_and_demo_reload(category):
    if category not in DATA or not Path(f"results/{category}/runtime.csv").exists():
        pytest.skip("Integration test requires dataset and fitted weights")
    root = DATA[category]
    first = build_manifest(root, category, 42, .4)
    saved = pd.read_csv(f"results/{category}/manifest.csv", keep_default_na=False)
    assert first[["sample_id", "split"]].equals(saved[["sample_id", "split"]])
    assert first.sample_id.is_unique and first.pixel_sha256.is_unique
    assert set(first[first.split=="train"].label) == {0}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = Path("results")/category
    models = {"baseline": Template.load(folder/"template.npz"),
              "patchcore": PatchCore(CONFIG, device).load(folder/"memory_bank.pt")}
    for name, model in models.items():
        frame = pd.read_csv(folder/f"{name}_test.csv")
        row = frame.iloc[0]
        image = resize_rgb(decode(root/row.sample_id), CONFIG["image_size"])
        score, anomaly = model(image)
        assert anomaly.shape == (CONFIG["image_size"], CONFIG["image_size"])
        assert np.isfinite(anomaly).all()
        assert score == pytest.approx(row.score, rel=1e-3, abs=1e-3)

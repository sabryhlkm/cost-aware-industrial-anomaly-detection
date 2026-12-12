"""MVTec AD input validation and reproducible split assignment."""
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COUNTS = {
    "bottle": (209, {"good": 20, "broken_large": 20, "broken_small": 22, "contamination": 21}),
    "metal_nut": (220, {"good": 22, "bent": 25, "color": 22, "flip": 23, "scratch": 23}),
    "leather": (245, {"good": 32, "color": 19, "cut": 19, "fold": 17, "glue": 19, "poke": 18}),
}


def decode(path, flag=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flag)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def resize_rgb(bgr, size):
    return cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def read_mask(root, row, size):
    if not row.mask:
        return np.zeros((size, size), dtype=bool)
    mask = decode(root / row.mask, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0


def category_counts(folder):
    train = folder/"train"/"good"
    test = folder/"test"
    masks = folder/"ground_truth"
    if not all(path.is_dir() for path in (train, test/"good", masks)):
        raise ValueError("Expected train/good, test/good, test defect folders and ground_truth.")
    defects = {path.name: len(list(path.glob("*.png"))) for path in sorted(test.iterdir())
               if path.is_dir() and not path.name.startswith(".")}
    count = len(list(train.glob("*.png")))
    if not count or not defects.get("good") or len(defects) < 2 or not all(defects.values()):
        raise ValueError("Expected PNG training images, good test images and at least one defect folder with PNGs.")
    if any(not (masks/name).is_dir() for name in defects if name != "good"):
        raise ValueError("Each test defect folder needs a matching ground_truth folder.")
    return count, defects


def discover_categories(directory):
    """Return category names and their dataset roots, preferring direct extraction."""
    discovered = {}
    if not directory.is_dir():
        return discovered
    roots = [directory]
    roots.extend(path for path in sorted(directory.iterdir())
                 if path.is_dir() and not path.name.startswith(".") and not (path/"train").exists())
    for root in roots:
        for folder in sorted(root.iterdir()):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            try:
                category_counts(folder)
            except (OSError, ValueError):
                continue
            discovered.setdefault(folder.name, root)
    return dict(sorted(discovered.items()))


def build_manifest(root, category, seed, validation_fraction, *, academic=True, mask_hashes=False):
    rng = np.random.default_rng(seed)
    train, defects = COUNTS[category] if academic else category_counts(root/category)
    if not academic and (train < 2 or any(count < 2 for count in defects.values())):
        raise ValueError("Preparation requires at least two training images and two test images per class for labeled validation and holdout splits.")
    groups = [("train", "good", train)]
    groups.extend(("test", defect, count) for defect, count in sorted(defects.items()))
    rows = []
    seen = set()
    expected_masks = set()
    for origin, defect, count in groups:
        images = sorted((root / category / origin / defect).glob("*.png"))
        if len(images) != count:
            raise ValueError(f"{category}/{origin}/{defect}: expected {count} images, got {len(images)}")
        val_count = min(count - 1, max(1, round(count * validation_fraction)))
        validation = set(rng.permutation(count)[:val_count]) if origin == "test" else set()
        for index, path in enumerate(images):
            image = decode(path)
            height, width = image.shape[:2]
            digest = sha256(image.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate image pixels at {path}")
            seen.add(digest)
            mask_path = ""
            pixels = 0.0
            mask_digest = ""
            if defect != "good":
                mask = root / category / "ground_truth" / defect / f"{path.stem}_mask.png"
                array = decode(mask, cv2.IMREAD_GRAYSCALE)
                if array.shape != (height, width) or not array.any():
                    raise ValueError(f"Invalid mask at {mask}")
                mask_path = mask.relative_to(root).as_posix()
                expected_masks.add(mask_path)
                pixels = (array > 0).mean()
                if mask_hashes:
                    mask_digest = sha256((array > 0).tobytes()).hexdigest()
            rel = path.relative_to(root).as_posix()
            split = "validation" if index in validation else origin
            rows.append(dict(sample_id=rel, category=category, image=rel, label=int(defect != "good"),
                             defect=defect, mask=mask_path, height=height, width=width, split=split,
                             pixel_sha256=digest, defect_pixel_fraction=pixels))
            if mask_hashes:
                rows[-1]["mask_sha256"] = mask_digest
    actual_masks = {p.relative_to(root).as_posix() for p in (root / category / "ground_truth").glob("*/*.png")}
    if expected_masks != actual_masks:
        raise ValueError(f"Unexpected mask files for {category}")
    actual_images = {p.relative_to(root).as_posix() for origin in ("train", "test")
                     for p in (root / category / origin).glob("*/*.png")}
    if actual_images != {row["image"] for row in rows}:
        raise ValueError(f"Unexpected image files for {category}")
    return pd.DataFrame(rows)

"""Dataset loaders for KSDD2, MVTec AD and VisA.

Every loader returns a list of Sample objects, so the rest of the code does not care
which dataset an image came from. Expected folder layouts are documented in data/README.md.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class Sample:
    image_path: Path
    label: int  # 0 = normal, 1 = defective
    mask_path: Path | None = None
    defect_type: str = "good"
    domain: str = ""


# ---------------- loaders ----------------
def load_ksdd2(root: str | Path, split: str = "train") -> list[Sample]:
    """KSDD2: <root>/train and <root>/test, files like 10000.png + 10000_GT.png.
    An image is defective if its GT mask has any non-zero pixel."""
    folder = Path(root) / split
    samples = []
    for img in sorted(folder.glob("*.png")):
        if img.stem.endswith("_GT"):
            continue
        gt = img.with_name(f"{img.stem}_GT.png")
        label = int(np.array(Image.open(gt)).max() > 0) if gt.exists() else 0
        samples.append(Sample(img, label, gt if gt.exists() else None, "defect" if label else "good", "ksdd2"))
    if not samples:
        raise FileNotFoundError(f"No KSDD2 images in {folder}. See data/README.md.")
    return samples


def load_mvtec(root: str | Path, category: str, split: str = "train") -> list[Sample]:
    """MVTec AD: <root>/<category>/{train/good, test/<type>, ground_truth/<type>/<name>_mask.png}."""
    base = Path(root) / category
    samples = []
    for type_dir in sorted((base / split).iterdir()):
        if not type_dir.is_dir():
            continue
        for img in sorted(p for p in type_dir.iterdir() if p.suffix.lower() in IMG_EXT):
            label = int(type_dir.name != "good")
            mask = base / "ground_truth" / type_dir.name / f"{img.stem}_mask.png" if label else None
            samples.append(Sample(img, label, mask, type_dir.name, f"mvtec_{category}"))
    if not samples:
        raise FileNotFoundError(f"No MVTec images in {base / split}. See data/README.md.")
    return samples


def load_visa(root: str | Path, category: str, split: str = "train") -> list[Sample]:
    """VisA using its split_csv/1cls.csv (columns: object, split, label, image, mask)."""
    root = Path(root)
    samples = []
    with open(root / "split_csv" / "1cls.csv") as f:
        for row in csv.DictReader(f):
            if row["object"] != category or row["split"] != split:
                continue
            label = int(row["label"] == "anomaly")
            mask = root / row["mask"] if label and row.get("mask") else None
            samples.append(Sample(root / row["image"], label, mask, "defect" if label else "good", f"visa_{category}"))
    if not samples:
        raise FileNotFoundError(f"No VisA rows for {category}/{split}. See data/README.md.")
    return samples


# ---------------- splits ----------------
def split_normals(samples: list[Sample], n_holdout: int, seed: int = 0) -> tuple[list[Sample], list[Sample]]:
    """Split normal training images into (fit set, held-out set for threshold calibration)."""
    normals = [s for s in samples if s.label == 0]
    rng = random.Random(seed)
    rng.shuffle(normals)
    return normals[n_holdout:], normals[:n_holdout]


def take_shots(samples: list[Sample], k: int, seed: int = 0) -> list[Sample]:
    normals = [s for s in samples if s.label == 0]
    return random.Random(seed).sample(normals, min(k, len(normals)))


def balanced_subset(samples: list[Sample], n_per_class: int, seed: int = 0) -> list[Sample]:
    """Smaller test set with both classes, so experiments run quickly on a laptop."""
    rng = random.Random(seed)
    good = [s for s in samples if s.label == 0]
    bad = [s for s in samples if s.label == 1]
    return rng.sample(good, min(n_per_class, len(good))) + rng.sample(bad, min(n_per_class, len(bad)))


# ---------------- tensors ----------------
def load_image(path: Path, size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def load_mask(path: Path | None, size: int) -> np.ndarray:
    if path is None or not Path(path).exists():
        return np.zeros((size, size), dtype=np.uint8)
    m = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return (np.asarray(m) > 0).astype(np.uint8)


def to_tensors(samples: list[Sample], size: int) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    images = torch.stack([load_image(s.image_path, size) for s in samples])
    labels = np.array([s.label for s in samples])
    masks = np.stack([load_mask(s.mask_path, size) for s in samples])
    return images, labels, masks


def denormalize(x: torch.Tensor) -> np.ndarray:
    """Normalised tensor (3,H,W) -> uint8 image (H,W,3) for plotting."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)

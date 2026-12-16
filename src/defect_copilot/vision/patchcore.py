"""PatchCore anomaly detection, written from scratch in plain PyTorch.

Why our own implementation instead of a library?
- It is short enough to read and explain in an interview (the whole method is in this file).
- It runs on a MacBook (Apple MPS) or CPU, with no CUDA-only dependencies.
- Library APIs (e.g. anomalib 2.x) change often; this file will not break under us.

How PatchCore works, in four steps:
1. A CNN pretrained on ImageNet turns each image into a grid of patch features.
2. Training = store the patch features of NORMAL images in a "memory bank".
   (No defect images are needed, which matches real factories.)
3. Coreset subsampling keeps a small, representative subset of the bank so search stays fast.
4. At test time, every patch of a new image looks up its nearest neighbour in the bank.
   Far from every normal patch -> anomalous. The worst patch gives the image score,
   and the per-patch distances give the heatmap.

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .features import FeatureExtractor


@dataclass
class PatchCoreConfig:
    backbone: str = "wide_resnet50_2"  # "resnet18" is ~4x faster on a laptop
    layers: tuple[str, ...] = ("layer2", "layer3")
    feature_dim: int | None = 384  # shrink patch vectors (wide_resnet: 1536 -> 384) to fit laptop memory
    image_size: int = 256
    coreset_ratio: float = 0.1  # keep 10% of patch features
    max_coreset: int = 10_000  # hard cap so memory and time stay small on an 8 GB Mac
    projection_dim: int = 128  # random projection used only to speed up coreset selection
    blur_sigma: float = 4.0  # smooths the heatmap
    pretrained: bool = True
    seed: int = 0
    extra: dict = field(default_factory=dict)


def pick_device(preferred: str | None = None) -> torch.device:
    """Use Apple GPU (MPS) on a Mac if available, then CUDA, else CPU."""
    if preferred:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def greedy_coreset(features: torch.Tensor, n_select: int, projection_dim: int, seed: int = 0) -> torch.Tensor:
    """Pick n_select rows that cover the feature space well (k-center greedy).

    Each step adds the point that is currently FARTHEST from everything already chosen.
    This keeps rare-but-normal patterns that random sampling would throw away.
    Returns the indices of the chosen rows.
    """
    n = features.shape[0]
    if n_select >= n:
        return torch.arange(n, device=features.device)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Random projection: distances are roughly preserved, but computing them is much cheaper.
    if projection_dim and features.shape[1] > projection_dim:
        proj = torch.randn(features.shape[1], projection_dim, generator=gen) / projection_dim**0.5
        reduced = features @ proj.to(features.device, features.dtype)
    else:
        reduced = features

    # Squared distances via ||a||^2 - 2ab + ||b||^2: one matrix-vector product per step (fast).
    sq_norm = (reduced * reduced).sum(dim=1)
    selected = torch.empty(n_select, dtype=torch.long, device=features.device)
    idx = int(torch.randint(n, (1,), generator=gen))
    min_dist = torch.full((n,), float("inf"), device=features.device, dtype=reduced.dtype)
    for i in range(n_select):
        selected[i] = idx
        center = reduced[idx]
        dist = sq_norm - 2 * (reduced @ center) + sq_norm[idx]
        torch.minimum(min_dist, dist, out=min_dist)
        idx = int(torch.argmax(min_dist))
    return selected


def gaussian_blur(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur a batch of heatmaps (B, H, W) with a Gaussian kernel."""
    if sigma <= 0:
        return maps
    radius = int(4 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=maps.dtype, device=maps.device)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = k / k.sum()
    m = maps.unsqueeze(1)
    m = F.pad(m, (radius, radius, 0, 0), mode="reflect")
    m = F.conv2d(m, k.view(1, 1, 1, -1))
    m = F.pad(m, (0, 0, radius, radius), mode="reflect")
    m = F.conv2d(m, k.view(1, 1, -1, 1))
    return m.squeeze(1)


class PatchCore:
    """Fit on normal images, then score new images and produce heatmaps."""

    def __init__(self, config: PatchCoreConfig | None = None, device: str | None = None):
        self.config = config or PatchCoreConfig()
        self.device = pick_device(device)
        self.extractor = FeatureExtractor(
            backbone=self.config.backbone,
            layers=self.config.layers,
            pretrained=self.config.pretrained,
            reduce_dim=self.config.feature_dim,
        ).to(self.device)
        self.memory_bank: torch.Tensor | None = None
        self.feature_hw: tuple[int, int] | None = None
        self.threshold: float | None = None
        self.history: list[dict] = []  # what the bank was built from (for audit and the agent)

    # ---------- feature extraction ----------
    @torch.no_grad()
    def _patch_features(self, images: torch.Tensor, batch_size: int = 8) -> torch.Tensor:
        """images (N, 3, H, W), already normalised -> features (N, h, w, C)."""
        out = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size].to(self.device)
            feats = self.extractor(batch)  # (B, C, h, w)
            out.append(feats.permute(0, 2, 3, 1).cpu())
        feats = torch.cat(out)
        self.feature_hw = (feats.shape[1], feats.shape[2])
        return feats

    # ---------- training ----------
    def fit(self, images: torch.Tensor, source_name: str = "train") -> PatchCore:
        """Build the memory bank from NORMAL images only."""
        feats = self._patch_features(images).reshape(-1, self.extractor.out_channels)
        self.memory_bank = self._subsample(feats)
        self.history = [{"source": source_name, "n_images": int(len(images)), "mode": "fit"}]
        return self

    def add_normal_shots(self, images: torch.Tensor, source_name: str = "target_shots") -> PatchCore:
        """Few-shot domain adaptation: add a FEW normal images from a new domain.

        The new patches are added to the existing bank WITHOUT coreset subsampling,
        because with only a few images every patch matters.
        This is the 'show the model a small part of the new dataset' idea from the thesis.
        """
        if self.memory_bank is None:
            return self.fit(images, source_name)
        feats = self._patch_features(images).reshape(-1, self.extractor.out_channels)
        self.memory_bank = torch.cat([self.memory_bank, feats])
        self.history.append({"source": source_name, "n_images": int(len(images)), "mode": "add_shots"})
        return self

    def _subsample(self, feats: torch.Tensor) -> torch.Tensor:
        n_select = int(min(len(feats) * self.config.coreset_ratio, self.config.max_coreset))
        n_select = max(n_select, 1)
        try:  # coreset selection is the slow part, so try the GPU (MPS) first
            idx = greedy_coreset(feats.to(self.device), n_select, self.config.projection_dim, self.config.seed).cpu()
        except RuntimeError:  # some MPS versions miss an op: fall back to CPU
            idx = greedy_coreset(feats, n_select, self.config.projection_dim, self.config.seed)
        return feats[idx].contiguous()

    # ---------- inference ----------
    @torch.no_grad()
    def predict(self, images: torch.Tensor, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        """Return (image_scores (N,), anomaly_maps (N, H, W)) at the input resolution."""
        if self.memory_bank is None:
            raise RuntimeError("Call fit() before predict().")
        feats = self._patch_features(images)
        n, h, w, c = feats.shape
        flat = feats.reshape(-1, c).to(self.device)
        bank = self.memory_bank.to(self.device)

        dists = []
        for i in range(0, len(flat), chunk):
            d = torch.cdist(flat[i : i + chunk], bank)  # distance to every stored normal patch
            dists.append(d.min(dim=1).values)  # nearest normal patch
        patch_scores = torch.cat(dists).reshape(n, h, w).cpu()

        image_scores = patch_scores.reshape(n, -1).max(dim=1).values
        maps = F.interpolate(patch_scores.unsqueeze(1), size=images.shape[-2:], mode="bilinear", align_corners=False)
        maps = gaussian_blur(maps.squeeze(1), self.config.blur_sigma)
        return image_scores.numpy(), maps.numpy()

    def is_defective(self, score: float) -> bool:
        """The pass/fail decision. Deterministic: a number compared to a calibrated threshold.
        The LLM never makes this decision."""
        if self.threshold is None:
            raise RuntimeError("Calibrate a threshold first (see metrics.calibrate_threshold).")
        return bool(score >= self.threshold)

    # ---------- save / load ----------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.memory_bank, path / "memory_bank.pt")
        meta = {
            "config": asdict(self.config),
            "feature_hw": self.feature_hw,
            "threshold": self.threshold,
            "history": self.history,
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> PatchCore:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        cfg = meta["config"]
        cfg["layers"] = tuple(cfg["layers"])
        model = cls(PatchCoreConfig(**cfg), device=device)
        model.memory_bank = torch.load(path / "memory_bank.pt", map_location="cpu")
        model.feature_hw = tuple(meta["feature_hw"]) if meta["feature_hw"] else None
        model.threshold = meta["threshold"]
        model.history = meta["history"]
        return model

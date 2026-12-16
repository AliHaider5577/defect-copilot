"""Evaluation metrics and threshold calibration."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Image-level AUROC: 1.0 = every defective image scores above every normal one. 0.5 = random."""
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray, max_pixels: int = 2_000_000, seed: int = 0) -> float:
    """Pixel-level AUROC (how well the heatmap finds the defect area).
    Subsamples pixels so it stays fast on a laptop."""
    y = (masks.reshape(-1) > 0).astype(np.uint8)
    s = maps.reshape(-1)
    if len(y) > max_pixels:
        idx = np.random.default_rng(seed).choice(len(y), max_pixels, replace=False)
        y, s = y[idx], s[idx]
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def calibrate_threshold(normal_scores: np.ndarray, quantile: float = 0.99, margin: float = 1.05) -> float:
    """Pick the pass/fail threshold using ONLY normal images (defects are rare in real life).

    Rule: slightly above the 99th percentile of scores on held-out normal images.
    This targets roughly <=1% false alarms. It is simple, explainable and reproducible.
    """
    return float(np.quantile(normal_scores, quantile) * margin)


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """For reporting only (it peeks at defect labels): threshold with the best F1."""
    candidates = np.unique(scores)
    best = (0.0, float(candidates[0]))
    for t in candidates:
        f1 = f1_score(labels, scores >= t)
        if f1 > best[0]:
            best = (float(f1), float(t))
    return best[1], best[0]


def classification_report(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    return {
        "threshold": threshold,
        "recall_defects": tp / max(tp + fn, 1),
        "false_alarm_rate": fp / max(fp + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }

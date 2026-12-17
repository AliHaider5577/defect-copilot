"""Reusable evaluation for the defect-description step (used by notebooks 04b and later).

Keeps the notebooks short and makes the logic testable:
- select_items(): pick a balanced set of defect images and compute heatmap facts once
- run_conditions(): ask the LLM under several conditions, with a resumable cache
- summarize(): accuracy, macro-F1, "other" rate, speed and tokens per condition
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score

from .describe import CATALOGS, describe_defect
from .llm.client import LLMClient
from .vision.data import load_mvtec, to_tensors
from .vision.region import region_facts


@dataclass
class Condition:
    name: str  # label used in tables, e.g. "B: v2 prompt + box/zoom"
    view: str  # full | boxed_zoom | ref_boxed_zoom
    version: str  # v1 | v2


def pointing_hit(peak_xy, mask_path, size) -> bool:
    """Is the heatmap's hottest point on (or within 3% of the image from) the real defect?"""
    m = np.array(Image.open(mask_path).convert("L")) > 0
    x, y = peak_xy
    r = max(2, int(0.03 * max(size)))
    return bool(m[max(0, y - r): y + r + 1, max(0, x - r): x + r + 1].any())


def select_items(data_root, categories, detectors, n_per_type: int, image_size: int, seed: int = 0) -> list[dict]:
    """Balanced defect images per type (same seed = same images as notebook 04), with heatmap facts."""
    items = []
    for cat in categories:
        test = load_mvtec(Path(data_root), cat, "test")
        rng = random.Random(seed)
        for dtype in CATALOGS["v1"][cat]:
            pool = [s for s in test if s.defect_type == dtype]
            for s in rng.sample(pool, min(n_per_type, len(pool))):
                x, _, _ = to_tensors([s], image_size)
                score, amap = detectors[cat].predict(x)
                size = Image.open(s.image_path).size
                facts = region_facts(amap[0], size)
                items.append({"product": cat, "true_type": dtype, "image": str(s.image_path), "facts": facts,
                              "score": float(score[0]), "pointing_hit": pointing_hit(facts.peak_xy, s.mask_path, size)})
    return items


def reference_images(data_root, categories) -> dict[str, str]:
    """One fixed normal training image per product, used as the visual reference."""
    return {cat: str(sorted((Path(data_root) / cat / "train" / "good").glob("*.png"))[0]) for cat in categories}


def _load_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            cache[(r["image"], r["view"], r["llm_model"])] = r
    return cache


def run_conditions(client: LLMClient, items: list[dict], conditions: list[Condition], cache_path: Path,
                   references: dict[str, str] | None = None, progress=None) -> pd.DataFrame:
    """Ask the LLM for every item under every condition. Successful answers are cached;
    failed ones (network, rate limit) are NOT cached, so a re-run retries only those."""
    cache_path = Path(cache_path)
    cache = _load_cache(cache_path)
    model_id = f"{client.provider}:{client.model}"
    rows = []
    jobs = [(it, c) for it in items for c in conditions]
    for it, c in (progress(jobs) if progress else jobs):
        view_label = c.view if c.version == "v1" else f"{c.view}@{c.version}"
        key = (it["image"], view_label, model_id)
        if key not in cache:
            ref = references.get(it["product"]) if references else None
            report, res = describe_defect(client, it["image"], it["facts"], it["product"], view=c.view,
                                          version=c.version, reference_image=ref)
            r = report.to_dict() | {"image": it["image"], "true_type": it["true_type"],
                                    "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                                    "attempts": res.attempts, "error": res.error}
            if report.llm_ok:
                cache[key] = r
                with cache_path.open("a") as f:
                    f.write(json.dumps(r) + "\n")
        else:
            r = cache[key]
        rows.append(r | {"condition": c.name, "pointing_hit": it["pointing_hit"]})
    df = pd.DataFrame(rows)
    df["correct"] = df["defect_type"] == df["true_type"]
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, d in df.groupby("condition", sort=False):
        out.append({
            "condition": name,
            "accuracy": round(d.correct.mean(), 3),
            "macro_f1": round(f1_score(d.true_type, d.defect_type.fillna("none"), average="macro"), 3),
            "said_other": round((d.defect_type == "other").mean(), 3),
            "failed_calls": int((~d.llm_ok).sum()),
            "sec_per_call": round(d.llm_seconds.mean(), 1),
            "tokens_per_call": int((d.input_tokens + d.output_tokens).mean()),
            "n": len(d),
        })
    return pd.DataFrame(out)


def per_type_accuracy(df: pd.DataFrame, types: list[str]) -> pd.DataFrame:
    d = df[df.true_type.isin(types)]
    return d.pivot_table(index=["product", "true_type"], columns="condition", values="correct",
                         aggfunc="mean", sort=False).round(2)

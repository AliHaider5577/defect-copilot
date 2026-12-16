"""Builds tiny fake MVTec- and KSDD2-style folders to test loaders and the few-shot experiment."""
import numpy as np
from PIL import Image

from defect_copilot.vision import PatchCoreConfig
from defect_copilot.vision.data import load_ksdd2, load_mvtec
from defect_copilot.vision.experiments import run_few_shot, summarize


def _img(path, defect=False, seed=0):
    rng = np.random.default_rng(seed)
    a = (rng.random((64, 64, 3)) * 50).astype(np.uint8)
    if defect:
        a[20:24, 10:50] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)
    return a


def make_mvtec(root, cat="tile"):
    for i in range(6):
        _img(root / cat / "train" / "good" / f"{i:03d}.png", seed=i)
    for i in range(3):
        _img(root / cat / "test" / "good" / f"{i:03d}.png", seed=100 + i)
        _img(root / cat / "test" / "crack" / f"{i:03d}.png", defect=True, seed=200 + i)
        m = np.zeros((64, 64), np.uint8)
        m[20:24, 10:50] = 255
        (root / cat / "ground_truth" / "crack").mkdir(parents=True, exist_ok=True)
        Image.fromarray(m).save(root / cat / "ground_truth" / "crack" / f"{i:03d}_mask.png")


def make_ksdd2(root):
    for split, n in (("train", 6), ("test", 4)):
        for i in range(n):
            d = split == "test" and i % 2 == 1
            _img(root / split / f"{i}.png", defect=d, seed=300 + i)
            m = np.zeros((64, 64), np.uint8)
            if d:
                m[20:24, 10:50] = 255
            Image.fromarray(m).save(root / split / f"{i}_GT.png")


def test_loaders(tmp_path):
    make_mvtec(tmp_path / "mvtec")
    make_ksdd2(tmp_path / "ksdd2")
    tr = load_mvtec(tmp_path / "mvtec", "tile", "train")
    te = load_mvtec(tmp_path / "mvtec", "tile", "test")
    assert len(tr) == 6 and sum(s.label for s in te) == 3
    assert all(s.mask_path.exists() for s in te if s.label)
    k = load_ksdd2(tmp_path / "ksdd2", "test")
    assert [s.label for s in k] == [0, 1, 0, 1]


def test_few_shot_runs(tmp_path):
    make_mvtec(tmp_path / "mvtec")
    make_ksdd2(tmp_path / "ksdd2")
    cfg = PatchCoreConfig(backbone="resnet18", image_size=64, pretrained=False, coreset_ratio=0.5, blur_sigma=1.0)
    res = run_few_shot(
        load_mvtec(tmp_path / "mvtec", "tile", "train"),
        load_ksdd2(tmp_path / "ksdd2", "train"),
        load_ksdd2(tmp_path / "ksdd2", "test"),
        shots=(1, 2), seeds=(0,), config=cfg, device="cpu",
    )
    summ = summarize(res)
    assert set(summ) == {"source_only", "target_only", "source+shots"}
    assert list(summ["source+shots"]) == [1, 2]

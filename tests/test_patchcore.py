"""Fast tests that run without datasets or internet (random weights, synthetic images)."""
import numpy as np
import torch

from defect_copilot.vision import PatchCore, PatchCoreConfig
from defect_copilot.vision.metrics import calibrate_threshold, image_auroc
from defect_copilot.vision.patchcore import greedy_coreset


def make_images(n, defect=False, size=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(n, 3, size, size, generator=g) * 0.2  # fine noise texture
    if defect:
        for i in range(n):
            r = int(torch.randint(10, size - 20, (1,), generator=g))
            base[i, :, r : r + 4, 10:50] = 3.0  # bright scratch
    return base


def small_model():
    cfg = PatchCoreConfig(backbone="resnet18", image_size=64, pretrained=False, coreset_ratio=0.5, blur_sigma=1.0)
    return PatchCore(cfg, device="cpu")


def test_coreset_picks_unique_indices():
    x = torch.randn(500, 32)
    idx = greedy_coreset(x, 50, projection_dim=8)
    assert len(idx) == 50 and len(set(idx.tolist())) == 50


def test_fit_predict_shapes_and_separation():
    model = small_model().fit(make_images(8, seed=1))
    normal = make_images(6, seed=2)
    defect = make_images(6, defect=True, seed=3)
    scores, maps = model.predict(torch.cat([normal, defect]))
    assert scores.shape == (12,) and maps.shape == (12, 64, 64)
    labels = np.array([0] * 6 + [1] * 6)
    assert image_auroc(labels, scores) > 0.9


def test_add_shots_grows_bank_and_threshold_roundtrip(tmp_path):
    model = small_model().fit(make_images(4, seed=1))
    before = len(model.memory_bank)
    model.add_normal_shots(make_images(2, seed=5))
    assert len(model.memory_bank) > before
    s, _ = model.predict(make_images(4, seed=6))
    model.threshold = calibrate_threshold(s)
    model.save(tmp_path / "m")
    loaded = PatchCore.load(tmp_path / "m", device="cpu")
    assert loaded.threshold == model.threshold
    assert torch.equal(loaded.memory_bank, model.memory_bank)
    assert [h["mode"] for h in loaded.history] == ["fit", "add_shots"]

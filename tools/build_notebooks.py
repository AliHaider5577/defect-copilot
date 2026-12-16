"""Generates the teaching notebooks in notebooks/ from plain Python, so they stay clean in git.

Run:  python tools/build_notebooks.py
(Re-running overwrites the notebooks, including outputs. Edit this file, not the .ipynb, for structural changes.)
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

SETUP = """\
# --- Setup: make the project code importable and pick the device ---
import sys, json, time
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import matplotlib.pyplot as plt

from defect_copilot.vision import PatchCore, PatchCoreConfig, pick_device

DATA = ROOT / "data"
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
PRETRAINED = True   # ImageNet weights (downloaded once, ~130 MB). Keep True.
print("Project root:", ROOT)
print("Device:", pick_device())"""


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def save(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.mkdir(exist_ok=True)
    nbf.write(nb, OUT / name)
    print("wrote", OUT / name)


# --------------------------------------------------------------------------------------------
nb01 = [
    md("""
# 01. Explore the datasets

**Goal:** look at the data before training anything. A senior engineer always does this first:
wrong labels, odd image sizes or class imbalance change every decision after this.

**Datasets used in this project**

| Dataset | What it shows | Why we use it | Licence |
|---|---|---|---|
| KolektorSDD2 (KSDD2) | Real production surfaces from Kolektor (Slovenia), defects like scratches and spots | Real factory data, used in the MSc thesis | CC BY-NC-SA 4.0 |
| MVTec AD (tile, wood, metal_nut, screw) | Industrial textures and objects with labelled defect types | Standard benchmark; defect **type** labels let us test the LLM later | CC BY-NC-SA 4.0 |

Both are free for non-commercial use, which covers a portfolio project. Download steps are in `data/README.md`.
"""),
    code(SETUP),
    code("""
from collections import Counter
from defect_copilot.vision.data import load_ksdd2, load_mvtec

datasets = {}
try:
    datasets["ksdd2/train"] = load_ksdd2(DATA / "ksdd2", "train")
    datasets["ksdd2/test"] = load_ksdd2(DATA / "ksdd2", "test")
except FileNotFoundError as e:
    print("KSDD2 not found yet:", e)

MVTEC_CATEGORIES = ["tile", "wood", "metal_nut", "screw"]
for cat in MVTEC_CATEGORIES:
    try:
        datasets[f"mvtec_{cat}/train"] = load_mvtec(DATA / "mvtec_ad", cat, "train")
        datasets[f"mvtec_{cat}/test"] = load_mvtec(DATA / "mvtec_ad", cat, "test")
    except FileNotFoundError:
        print(f"MVTec '{cat}' not downloaded (optional).")

for name, samples in datasets.items():
    c = Counter(s.label for s in samples)
    print(f"{name:22s} total={len(samples):5d}  normal={c[0]:5d}  defective={c[1]:4d}")
"""),
    md("""
**What to notice**

- Training sets are (almost) all **normal**. That is realistic: factories have plenty of good parts and few defects.
  It is also why we use PatchCore, which learns only from normal images.
- KSDD2's train split also contains some defective images. We **ignore them for training** and use only normals.
- Test sets mix normal and defective images so we can measure performance.
"""),
    code("""
from PIL import Image

def show_examples(samples, title, n=4):
    good = [s for s in samples if s.label == 0][:n]
    bad = [s for s in samples if s.label == 1][:n]
    fig, axes = plt.subplots(3, n, figsize=(3 * n, 8))
    for i in range(n):
        if i < len(good):
            axes[0, i].imshow(Image.open(good[i].image_path).convert("RGB")); axes[0, i].set_title("normal")
        if i < len(bad):
            axes[1, i].imshow(Image.open(bad[i].image_path).convert("RGB")); axes[1, i].set_title(bad[i].defect_type)
            if bad[i].mask_path is not None:
                axes[2, i].imshow(Image.open(bad[i].mask_path), cmap="gray"); axes[2, i].set_title("ground-truth mask")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title); plt.tight_layout(); plt.show()

for name, samples in datasets.items():
    if name.endswith("/test"):
        show_examples(samples, name)
"""),
    code("""
# Image sizes: PatchCore resizes everything to a square (256 x 256 by default).
for name, samples in datasets.items():
    if name.endswith("/test"):
        sizes = Counter(Image.open(s.image_path).size for s in samples[:50])
        print(f"{name:22s} most common sizes: {sizes.most_common(3)}")
"""),
    code("""
# Defect types per MVTec category (we use these later to check the LLM's defect descriptions)
for name, samples in datasets.items():
    if name.startswith("mvtec") and name.endswith("/test"):
        print(name, dict(Counter(s.defect_type for s in samples if s.label == 1)))
"""),
    md("""
## Takeaways
1. Training uses **normal images only**, so the method fits real factories.
2. KSDD2 images are tall and narrow (about 230 x 630). Resizing to a square stretches them; PatchCore
   still works because it compares patches with patches from images that were stretched the same way.
3. MVTec gives defect **type** names, which become the ground truth for the LLM description step in notebook 04.

Next: `02_patchcore_baseline.ipynb`.
"""),
]

# --------------------------------------------------------------------------------------------
nb02 = [
    md("""
# 02. PatchCore baseline

**Goal:** train an anomaly detector on normal KSDD2 images, choose a pass/fail threshold the honest way,
and measure it.

### How PatchCore works (read `src/defect_copilot/vision/patchcore.py`, it's short)
1. A CNN pretrained on ImageNet turns each image into a 32 x 32 grid of **patch features**.
2. "Training" = store the patch features of **normal** images in a **memory bank**. No gradient descent.
3. **Coreset subsampling** keeps ~10% of the bank, choosing patches that cover all normal patterns.
4. Test time: each patch finds its **nearest normal patch**. Large distance = anomalous.
   Image score = the worst patch. Heatmap = all patch distances, upsampled and smoothed.

### The threshold, done properly
The model gives a score, not a yes/no. We pick the threshold **using only held-out normal images**
(99th percentile x 1.05), because in a real factory you can't wait to collect many defects first.
This decision is **deterministic** and is the only pass/fail rule in the whole system. The LLM never overrides it.
"""),
    code(SETUP),
    code("""
from defect_copilot.vision.data import load_ksdd2, split_normals, to_tensors, denormalize
from defect_copilot.vision.metrics import image_auroc, pixel_auroc, calibrate_threshold, classification_report, best_f1_threshold

# Settings sized for a MacBook M1 with 8 GB RAM. Raise N_TRAIN if you have more memory/time.
N_TRAIN = 200        # normal images in the memory bank
N_HOLDOUT = 50       # normal images kept aside to calibrate the threshold
config = PatchCoreConfig(backbone="wide_resnet50_2", image_size=256, pretrained=PRETRAINED)

train = load_ksdd2(DATA / "ksdd2", "train")
test = load_ksdd2(DATA / "ksdd2", "test")
fit_set, holdout = split_normals(train, N_HOLDOUT, seed=0)
fit_set = fit_set[:N_TRAIN]
print(f"fit on {len(fit_set)} normal images, calibrate on {len(holdout)}, test on {len(test)} "
      f"({sum(s.label for s in test)} defective)")
"""),
    code("""
t0 = time.time()
x_fit, _, _ = to_tensors(fit_set, config.image_size)
model = PatchCore(config).fit(x_fit, source_name="ksdd2_train")
print(f"Memory bank: {tuple(model.memory_bank.shape)}  built in {time.time() - t0:.0f}s")
"""),
    code("""
# Threshold from held-out NORMAL images only
x_hold, _, _ = to_tensors(holdout, config.image_size)
hold_scores, _ = model.predict(x_hold)
model.threshold = calibrate_threshold(hold_scores)
print(f"threshold = {model.threshold:.3f}  (normal held-out scores: min {hold_scores.min():.3f}, max {hold_scores.max():.3f})")
"""),
    code("""
# Evaluate on the full test set (in chunks to keep memory low)
t0 = time.time()
scores, maps, labels, masks = [], [], [], []
for i in range(0, len(test), 64):
    x, y, m = to_tensors(test[i:i + 64], config.image_size)
    s, a = model.predict(x)
    scores.append(s); labels.append(y); masks.append(m)
    maps.append(a.astype(np.float16))  # half precision: heatmaps for 1000 images fit in memory
scores, labels = np.concatenate(scores), np.concatenate(labels)
maps, masks = np.concatenate(maps).astype(np.float32), np.concatenate(masks)
secs = time.time() - t0

results = {
    "dataset": "KSDD2", "backbone": config.backbone, "n_train": len(fit_set),
    "image_auroc": image_auroc(labels, scores),
    "pixel_auroc": pixel_auroc(masks, maps),
    "at_calibrated_threshold": classification_report(labels, scores, model.threshold),
    "ms_per_image": 1000 * secs / len(test),
}
f1_t, f1 = best_f1_threshold(labels, scores)
results["best_possible_f1_for_reference"] = f1
print(json.dumps(results, indent=2))
"""),
    md("""
**How to read this**
- **image AUROC**: ranking quality. 1.0 = every defective image scores above every normal one.
- **pixel AUROC**: does the heatmap point at the right pixels?
- **recall_defects / false_alarm_rate** at our calibrated threshold are what a factory manager cares about:
  how many defects we catch, and how often we stop the line for nothing.
- `best_possible_f1` peeks at test labels, so it is **only a reference**, never used to set the threshold.
"""),
    code("""
# Score distributions: the threshold should sit between the two groups
plt.figure(figsize=(7, 3.5))
plt.hist(scores[labels == 0], bins=40, alpha=0.6, label="normal")
plt.hist(scores[labels == 1], bins=40, alpha=0.6, label="defective")
plt.axvline(model.threshold, color="k", ls="--", label="calibrated threshold")
plt.xlabel("anomaly score"); plt.ylabel("images"); plt.legend(); plt.title("KSDD2 test scores")
plt.tight_layout(); plt.savefig(RESULTS / "02_ksdd2_score_hist.png", dpi=120); plt.show()
"""),
    code("""
# Heatmaps for the most anomalous test images
order = np.argsort(-scores)[:5]
fig, axes = plt.subplots(3, 5, figsize=(15, 9))
for j, i in enumerate(order):
    x, _, _ = to_tensors([test[i]], config.image_size)
    axes[0, j].imshow(denormalize(x[0])); axes[0, j].set_title(f"score {scores[i]:.2f} | label {labels[i]}")
    axes[1, j].imshow(maps[i], cmap="jet"); axes[1, j].set_title("heatmap")
    axes[2, j].imshow(masks[i], cmap="gray"); axes[2, j].set_title("ground truth")
for ax in axes.ravel(): ax.axis("off")
plt.tight_layout(); plt.savefig(RESULTS / "02_ksdd2_heatmaps.png", dpi=120); plt.show()
"""),
    code("""
model.save(MODELS / "ksdd2")
(RESULTS / "02_patchcore_ksdd2.json").write_text(json.dumps(results, indent=2))
print("Saved model to models/ksdd2 and metrics to results/02_patchcore_ksdd2.json")
"""),
    md("""
## Takeaways
- We now have a measured baseline, saved model and real numbers for the README (fill them in from the JSON,
  never by hand-typing guesses).
- If memory is tight: set `backbone="resnet18"` (about 4x faster, slightly lower accuracy) or lower `N_TRAIN`.

Next: `03_few_shot_adaptation.ipynb`, where a new production line arrives.
"""),
]

# --------------------------------------------------------------------------------------------
nb03 = [
    md("""
# 03. Few-shot domain adaptation: onboarding a new production line

**The real-world problem.** A factory has a working inspection model for one surface (domain A).
A new product or line starts (domain B). Collecting thousands of images and retraining takes weeks.
Can we get a usable model from **a handful of normal images** of B?

This is the idea from the MSc thesis (KSDD2 <-> marble), rebuilt here with public data:
**KSDD2 <-> MVTec AD tile**, in both directions.

**Three strategies, compared for k = 1, 2, 5, 10, 20 normal target images:**
| Strategy | Memory bank contains | Answers the question |
|---|---|---|
| source only | domain A only | How bad is the domain shift with no adaptation? |
| target only | the k images of B only | How far do k images get you alone? |
| **source + shots** | A, plus the k images of B added | Does keeping A's knowledge help when B data is tiny? |

Each k is repeated with 3 random seeds (different images picked) and we plot mean +- std.
Later, the **agent** calls this as a tool when an operator says "we started a new line".
"""),
    code(SETUP),
    code("""
from defect_copilot.vision.data import load_ksdd2, load_mvtec, balanced_subset
from defect_copilot.vision.experiments import run_few_shot, summarize, plot_curve

config = PatchCoreConfig(backbone="wide_resnet50_2", image_size=256, pretrained=PRETRAINED)
SHOTS = (1, 2, 5, 10, 20)
SEEDS = (0, 1, 2)

ksdd2_train, ksdd2_test = load_ksdd2(DATA / "ksdd2", "train"), load_ksdd2(DATA / "ksdd2", "test")
tile_train, tile_test = load_mvtec(DATA / "mvtec_ad", "tile", "train"), load_mvtec(DATA / "mvtec_ad", "tile", "test")

# Balanced, smaller KSDD2 test set (100 normal + 100 defective) so each run takes minutes, not an hour
ksdd2_test_small = balanced_subset(ksdd2_test, 100, seed=0)
print(len(ksdd2_test_small), "KSDD2 test images |", len(tile_test), "tile test images")
"""),
    code("""
t0 = time.time()
res_a = run_few_shot(tile_train, ksdd2_train, ksdd2_test_small, shots=SHOTS, seeds=SEEDS, config=config)
sum_a = summarize(res_a)
print(f"tile -> KSDD2 done in {(time.time() - t0) / 60:.1f} min")

t0 = time.time()
res_b = run_few_shot(ksdd2_train, tile_train, tile_test, shots=SHOTS, seeds=SEEDS, config=config)
sum_b = summarize(res_b)
print(f"KSDD2 -> tile done in {(time.time() - t0) / 60:.1f} min")
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
plot_curve(sum_a, "Source: MVTec tile  ->  Target: KSDD2", axes[0])
plot_curve(sum_b, "Source: KSDD2  ->  Target: MVTec tile", axes[1])
plt.tight_layout(); plt.savefig(RESULTS / "03_few_shot_curves.png", dpi=130); plt.show()
"""),
    code("""
def to_table(summary):
    rows = []
    for strategy, by_k in summary.items():
        for k, (mean, std) in by_k.items():
            rows.append(f"| {strategy} | {k} | {mean:.3f} +- {std:.3f} |")
    return "| strategy | k | image AUROC |\\n|---|---|---|\\n" + "\\n".join(rows)

print("tile -> KSDD2\\n" + to_table(sum_a))
print("\\nKSDD2 -> tile\\n" + to_table(sum_b))
out = {"tile_to_ksdd2": {s: {str(k): v for k, v in d.items()} for s, d in sum_a.items()},
       "ksdd2_to_tile": {s: {str(k): v for k, v in d.items()} for s, d in sum_b.items()},
       "config": {"backbone": config.backbone, "image_size": config.image_size, "shots": SHOTS, "seeds": SEEDS}}
(RESULTS / "03_few_shot.json").write_text(json.dumps(out, indent=2))
"""),
    md("""
## How to read the curves (write your own conclusions from YOUR numbers)
- The gap between **source only** and the other lines is the **domain shift**: a model from one surface
  does not transfer for free.
- If **source + shots** beats **target only** at small k, old knowledge helps when new data is scarce.
  If they are equal, the target shots do all the work, which is also a useful, honest finding.
- Where the curve flattens tells the factory **how many images to collect** when onboarding a line.
  That number is the business value of this notebook.

Interview line: *"I measured how many normal images a new production line needs before the detector is
reliable, and built that as a tool the agent can run with human approval."*
"""),
]

save("01_explore_datasets.ipynb", nb01)
save("02_patchcore_baseline.ipynb", nb02)
save("03_few_shot_adaptation.ipynb", nb03)

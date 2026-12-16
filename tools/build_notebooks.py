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

# --------------------------------------------------------------------------------------------
nb04 = [
    md("""
# 04. Defect descriptions with a vision LLM

**Goal:** when PatchCore flags a part, tell the operator *what kind* of defect it is, in words.

**Design (the important part)**
1. **PatchCore decides pass/fail.** The LLM only sees parts that are already flagged.
2. **We measure what can be measured** from the heatmap: location, size, number of spots
   (`vision/region.py`). The LLM is never asked for numbers.
3. The LLM picks a defect type from a **closed list** for that product (plus "other"), using a JSON schema.
   That makes every answer checkable against MVTec's labels.
4. We test two ways of showing the image (an **ablation**):
   - `full`: just the whole photo
   - `boxed_zoom`: the photo with a red box on the flagged area, plus a zoomed crop
   If the heatmap really helps the LLM, `boxed_zoom` should score higher.

**What we measure:** accuracy and macro-F1 of the defect type, valid-JSON rate, seconds per call,
and whether the heatmap peak lands on the real defect ("pointing accuracy", no LLM involved).

Which LLM runs is set in the `.env` file (copy `.env.example`): `gemini` (free tier, recommended on an 8 GB Mac),
`ollama` (local), or `anthropic` / `openai` (paid). Results are saved per model, so you can compare them later.
"""),
    code(SETUP),
    code("""
import os, random
import pandas as pd
from PIL import Image
from defect_copilot.llm import get_client, load_env_file, ollama_running
from defect_copilot.describe import DEFECT_CATALOG, describe_defect
from defect_copilot.vision.data import load_mvtec, split_normals, to_tensors
from defect_copilot.vision.metrics import image_auroc, calibrate_threshold
from defect_copilot.vision.region import region_facts, make_views

print("Settings loaded from:", load_env_file(ROOT))   # reads ROOT/.env (your API key stays out of git)
PROVIDER = os.environ.get("DEFECT_COPILOT_LLM", "ollama")
if PROVIDER == "ollama":
    assert ollama_running(os.environ.get("OLLAMA_HOST", "http://localhost:11434")), "Start the Ollama app first."
client = get_client(PROVIDER)
check = client.chat_json('Reply with the JSON object {"ok": true}')
assert check.data, f"LLM connection failed: {check.error} {check.raw[:200]}"
print(f"LLM: {client.provider} {client.model}  (test call OK in {check.seconds:.1f}s)")

CATEGORIES = ["metal_nut", "screw", "tile", "wood"]
N_PER_TYPE = 6          # defect images per defect type. 6 -> about 120 images. Raise for tighter numbers.
VIEWS = ["full", "boxed_zoom"]
config = PatchCoreConfig(backbone="wide_resnet50_2", image_size=256, pretrained=PRETRAINED)
n_calls = sum(len(DEFECT_CATALOG[c]) for c in CATEGORIES) * N_PER_TYPE * len(VIEWS)
print(f"{n_calls} LLM calls planned. At ~5-15 s each on an M1, expect {n_calls*5/60:.0f}-{n_calls*15/60:.0f} min.")
print("Answers are cached in results/04_cache.jsonl, so you can stop and re-run without losing work.")
"""),
    md("""
## Step 1: a PatchCore model per product
Same recipe as notebook 02: fit on normal images, threshold from held-out normal images only.
We also record the detection AUROC per product, which is useful on its own.
"""),
    code("""
detectors, detection_rows = {}, []
for cat in CATEGORIES:
    train = load_mvtec(DATA / "mvtec_ad", cat, "train")
    test = load_mvtec(DATA / "mvtec_ad", cat, "test")
    path = MODELS / f"mvtec_{cat}"
    if (path / "meta.json").exists():
        model = PatchCore.load(path)
    else:
        fit_set, holdout = split_normals(train, 20, seed=0)
        x, _, _ = to_tensors(fit_set[:200], config.image_size)
        model = PatchCore(config).fit(x, source_name=f"mvtec_{cat}")
        hx, _, _ = to_tensors(holdout, config.image_size)
        model.threshold = calibrate_threshold(model.predict(hx)[0])
        model.save(path)
    tx, ty, _ = to_tensors(test, config.image_size)
    scores, _ = model.predict(tx)
    detectors[cat] = model
    detection_rows.append({"product": cat, "image_auroc": round(image_auroc(ty, scores), 3),
                           "recall_at_threshold": round(float((scores[ty == 1] >= model.threshold).mean()), 3),
                           "false_alarm_rate": round(float((scores[ty == 0] >= model.threshold).mean()), 3)})
    print(detection_rows[-1])
pd.DataFrame(detection_rows)
"""),
    md("""
## Step 2: pick defect images and compute the measured facts
Balanced: the same number of images for every defect type, so accuracy is not driven by one common type.
"""),
    code("""
def pointing_hit(facts, mask_path, size):
    \"\"\"Is the heatmap's hottest point on (or within 3% of the image from) the real defect?\"\"\"
    m = np.array(Image.open(mask_path).convert("L")) > 0
    x, y = facts.peak_xy
    r = max(2, int(0.03 * max(size)))
    return bool(m[max(0, y - r): y + r + 1, max(0, x - r): x + r + 1].any())

items = []
for cat in CATEGORIES:
    test = load_mvtec(DATA / "mvtec_ad", cat, "test")
    rng = random.Random(0)
    for dtype in DEFECT_CATALOG[cat]:
        pool = [s for s in test if s.defect_type == dtype]
        for s in rng.sample(pool, min(N_PER_TYPE, len(pool))):
            x, _, _ = to_tensors([s], config.image_size)
            score, amap = detectors[cat].predict(x)
            size = Image.open(s.image_path).size
            facts = region_facts(amap[0], size)
            items.append({"product": cat, "true_type": dtype, "image": str(s.image_path), "facts": facts,
                          "score": float(score[0]), "flagged": bool(score[0] >= detectors[cat].threshold),
                          "pointing_hit": pointing_hit(facts, s.mask_path, size)})
print(len(items), "defect images selected")
print(f"Pointing accuracy (heatmap peak on the real defect): {np.mean([i['pointing_hit'] for i in items]):.1%}")
print(f"Flagged by PatchCore at the calibrated threshold: {np.mean([i['flagged'] for i in items]):.1%}")
"""),
    md("""
## Step 3: ask the LLM (cached)
We describe **all** selected defect images, including the few PatchCore missed, so the LLM score
measures the LLM alone. Each answer is cached by (image, view, model).
"""),
    code("""
from tqdm import tqdm

CACHE = RESULTS / "04_cache.jsonl"
cache = {}
if CACHE.exists():
    for line in CACHE.read_text().splitlines():
        r = json.loads(line); cache[(r["image"], r["view"], r["llm_model"])] = r

model_id = f"{client.provider}:{client.model}"
rows = []
for it in tqdm(items):
    for view in VIEWS:
        key = (it["image"], view, model_id)
        if key not in cache:
            report, res = describe_defect(client, it["image"], it["facts"], it["product"], view=view)
            r = report.to_dict() | {"image": it["image"], "true_type": it["true_type"],
                                    "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                                    "attempts": res.attempts, "error": res.error}
            cache[key] = r
            with CACHE.open("a") as f:
                f.write(json.dumps(r) + "\\n")
        rows.append(cache[key] | {"pointing_hit": it["pointing_hit"], "flagged": it["flagged"]})
df = pd.DataFrame(rows)
df["correct"] = df["defect_type"] == df["true_type"]
df.head()
"""),
    md("""
## Step 4: results
Chance level = 1 / (number of types for that product), because the test set is balanced.
"""),
    code("""
from sklearn.metrics import f1_score

summary = []
for view in VIEWS:
    d = df[df.view == view]
    summary.append({
        "view": view,
        "accuracy": round(d.correct.mean(), 3),
        "macro_f1": round(f1_score(d.true_type, d.defect_type.fillna("none"), average="macro"), 3),
        "valid_json_rate": round(d.llm_ok.mean(), 3),
        "said_other_rate": round((d.defect_type == "other").mean(), 3),
        "sec_per_call": round(d.llm_seconds.mean(), 1),
        "n": len(d),
    })
chance = np.mean([1 / len(DEFECT_CATALOG[c]) for c in df["product"]])
print(f"Chance level (random guess): {chance:.3f}")
pd.DataFrame(summary)
"""),
    code("""
# Accuracy per product and view
per_product = df.pivot_table(index="product", columns="view", values="correct", aggfunc="mean").round(3)
per_product["chance"] = [round(1 / len(DEFECT_CATALOG[c]), 3) for c in per_product.index]
per_product
"""),
    code("""
from sklearn.metrics import confusion_matrix

best_view = max(summary, key=lambda r: r["accuracy"])["view"]
fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(5 * len(CATEGORIES), 4.5))
for ax, cat in zip(np.atleast_1d(axes), CATEGORIES):
    d = df[(df.view == best_view) & (df["product"] == cat)]
    labels = list(DEFECT_CATALOG[cat]) + ["other"]
    cm = confusion_matrix(d.true_type, d.defect_type.fillna("other"), labels=labels)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax.set_title(f"{cat} ({best_view})"); ax.set_xlabel("LLM said"); ax.set_ylabel("true")
plt.tight_layout(); plt.savefig(RESULTS / "04_confusion.png", dpi=120); plt.show()
"""),
    code("""
# A few examples: what the LLM saw and what it said
ex = df[df.view == "boxed_zoom"].groupby("product").head(1)
fig, axes = plt.subplots(len(ex), 1, figsize=(10, 4.2 * len(ex)))
for ax, (_, r) in zip(np.atleast_1d(axes), ex.iterrows()):
    it = next(i for i in items if i["image"] == r["image"])
    import io
    ax.imshow(Image.open(io.BytesIO(make_views(r["image"], it["facts"])["boxed_zoom"])))
    ax.set_title(f"{r['product']} | true: {r['true_type']} | LLM: {r['defect_type']} ({r['confidence']})\\n"
                 f"{r['visual_description']}", fontsize=9)
    ax.axis("off")
plt.tight_layout(); plt.savefig(RESULTS / "04_examples.png", dpi=110); plt.show()
"""),
    code("""
out = {"llm": model_id, "n_per_type": N_PER_TYPE, "chance": round(float(chance), 3),
       "detection": detection_rows, "description": summary,
       "per_product": per_product.reset_index().to_dict(orient="records"),
       "pointing_accuracy": round(float(np.mean([i["pointing_hit"] for i in items])), 3)}
safe = model_id.replace(":", "_").replace("/", "_")
(RESULTS / f"04_descriptions_{safe}.json").write_text(json.dumps(out, indent=2))
df.drop(columns=[c for c in ["bbox"] if c in df]).to_csv(RESULTS / f"04_predictions_{safe}.csv", index=False)
print("Saved", f"results/04_descriptions_{safe}.json")
"""),
    md("""
## How to read this (write conclusions from YOUR numbers)
- Compare each product's accuracy with **chance**. Well above chance = the LLM adds real information.
- `boxed_zoom` vs `full` shows whether **pointing the LLM at the heatmap region** helps. Either answer is a
  finding worth one line in the README.
- The confusion matrices show *which* types get mixed up (for example screw thread_side vs thread_top).
  Those pairs are hard even for people, and are where a bigger model (Claude) may help: run this notebook
  again with `DEFECT_COPILOT_LLM=anthropic` and compare cost, speed and accuracy.
- `valid_json_rate` below 1.0 means the small model sometimes breaks the format; the retry handles most cases.

Next: notebook 05, the RAG knowledge base (manuals and incident history).
"""),
]

save("01_explore_datasets.ipynb", nb01)
save("02_patchcore_baseline.ipynb", nb02)
save("03_few_shot_adaptation.ipynb", nb03)
save("04_vlm_defect_descriptions.ipynb", nb04)

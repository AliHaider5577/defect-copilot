# Industrial Defect Copilot

[![tests](https://github.com/AliHaider5577/defect-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/AliHaider5577/defect-copilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CPU-ee4c2c)
![License](https://img.shields.io/badge/code-MIT-green)

**An AI assistant for visual quality inspection.** It detects defects on production parts, adapts to a new
production line from a few normal images, explains each defect with a vision LLM, recommends fixes from the
factory's own manuals with cited sources, and never changes a model without human approval. Runs on a MacBook Air M1.

[![Demo video](docs/media/social_preview.png)](docs/media/demo.mp4)
*90-second demo (silent, captioned): click the image above.*

**Full write-up with charts and FAQ:** [learnaiwithali.com/projects/industrial-defect-copilot](https://learnaiwithali.com/projects/industrial-defect-copilot/)

## Highlights (measured, see Results)

| | |
|---|---|
| Anomaly detection (PatchCore, written from scratch) | image AUROC **0.967**, pixel AUROC **0.989** on KolektorSDD2, 52 ms per image on an M1 |
| New production line from **5 normal images** | AUROC **0.953** vs 0.878 without adaptation (idea from my MSc thesis) |
| Vision-LLM defect naming after error analysis | **64% → 77%** accuracy (chance 21%); a normal reference image fixed "flipped part" from 0% to 100% |
| RAG over maintenance manuals | right section first **95%** of the time (keywords alone 82%), **0** invented citations, **100%** "I don't know" on unanswerable questions |
| Tool-using agent | **12 / 12** tasks handled correctly, including refusing to approve models or delete data |
| Cost discipline | normal parts use **0** LLM calls (0.2 s); a full defect report takes 2 calls (about 12 s) |

**Keywords:** industrial anomaly detection, visual inspection, quality control, PatchCore, few-shot domain adaptation,
vision-language model, multimodal LLM, RAG, hybrid search (BM25 + embeddings), LLM agent, tool calling, ReAct,
human-in-the-loop, LLM evaluation, Gemini API, Ollama, PyTorch, SQLite, Gradio, Docker, GitHub Actions, MVTec AD,
KolektorSDD2.

## Why this project

Research copilots for industrial anomaly detection (AnomalyGPT, Myriad, AD-Copilot) put a large vision-language
model in charge of the pass/fail decision, need a CUDA GPU, and stop at the heatmap. Benchmarks such as MMAD show
general multimodal LLMs are still well below industrial accuracy. See [`docs/01_research_gap_report.md`](docs/01_research_gap_report.md).

This project takes a different engineering approach:

| Layer | What does the work | Why |
|---|---|---|
| Pass / fail | **PatchCore** + threshold calibrated on normal images only | Measurable, repeatable, auditable |
| New production line | **Few-shot domain adaptation** (a few normal images) + human approval | Real lines change; nobody has thousands of labelled images |
| Defect description | Vision LLM on the flagged region | Turns a heatmap into words an operator understands |
| Causes and fixes | **RAG** over maintenance manuals, with checked citations | Answers must be traceable to a source |
| History | **SQL** over the incident log (read-only for the LLM) | Exact counts, not guesses |
| Orchestration | **Agent** with tools (inspect, adapt, search, query log, write report) | One assistant for the operator |
| Runs on | A MacBook (Apple MPS / CPU); Gemini free tier by default, Ollama (local), Claude or OpenAI with one setting | No GPU server needed |

## Architecture

```
photo ─► PatchCore (score + heatmap) ─► calibrated threshold ─► PASS  (no LLM call)
                                                              └─► DEFECT
                                                                    │
     vision LLM (defect type, with a normal reference) ◄────────────┤
     severity (policy table QP-02) ◄────────────────────────────────┤
     RAG over manuals (cited sections) ◄────────────────────────────┤
     SQL over incident history + recurring-defect rule (QP-03) ◄────┘
                                                                    │
operator ◄── report / chat agent (tools, read-only) ◄───────────────┘

"new line, here are 5 normal images" ─► few-shot adaptation ─► held-out AUROC ─► PENDING ─► human approves ─► active
```

## Roadmap

- [x] Research and gap report
- [x] PatchCore from scratch (plain PyTorch, runs on M1) + tests + CI
- [x] Notebooks 01–03: data exploration, baseline, few-shot adaptation experiment
- [x] Notebook 04: vision LLM defect descriptions, evaluated against MVTec defect types (Gemini 3.1 Flash-Lite)
- [x] Notebook 04b: version 2 of the description step, driven by the v1 error analysis: 64% → 77% accuracy
- [x] Notebook 05: RAG over maintenance manuals: BM25 vs embeddings vs hybrid, product filter, checked citations, "I don't know" test
- [x] Notebook 06: inspection workflow, tool-using chat agent (12/12), incident database, recurring-defect rule, human approval of new models
- [x] Gradio web app (inspect, chat with the agent, approve models) and Dockerfile
- [x] Demo video ([docs/media/demo.mp4](docs/media/demo.mp4))

## Results

Measured on a MacBook Air M1 (Apple MPS), `wide_resnet50_2` backbone, 256 x 256 images. Source files: `results/`.

### PatchCore on KSDD2 (200 normal training images, full test set: 894 normal, 110 defective)

| Metric | Value |
|---|---|
| Image AUROC | **0.967** |
| Pixel AUROC | **0.989** |
| Threshold | set from 50 held-out **normal** images only (99th percentile x 1.05) |
| Defects caught (recall) at that threshold | 75.5% (83 / 110) |
| False alarms at that threshold | 0.8% (7 / 894) |
| Precision | 92.2% |
| Speed | 52 ms per image |

![KSDD2 heatmaps](results/02_ksdd2_heatmaps.png)

The threshold is deliberately conservative (very few false alarms). Moving it trades recall against false alarms;
the score histogram (`results/02_ksdd2_score_hist.png`) shows where the two groups overlap.

### Few-shot domain adaptation (mean of 3 random seeds)

Image AUROC on the target domain after showing k **normal** target images.
KSDD2 target uses a balanced subset of 100 normal + 100 defective test images.

| Direction | No target images | k = 1 | k = 5 | k = 20 |
|---|---|---|---|---|
| MVTec tile → KSDD2 (source + target shots) | 0.878 | 0.914 | 0.953 | 0.957 |
| MVTec tile → KSDD2 (target shots only) | — | 0.909 | 0.950 | 0.958 |
| KSDD2 → MVTec tile (source + target shots) | 0.763 | 0.998 | 1.000 | 1.000 |

![Few-shot curves](results/03_few_shot_curves.png)

**What this shows**
- Domain shift is real: using a model from the other surface without adaptation loses up to 24 AUROC points.
- **Five normal images of a new surface recover almost all of the performance** (0.953 vs 0.957 with 20 on KSDD2).
- Keeping the source memory bank gives no clear gain here: the target images do the work. With k = 1 it does
  make results more stable across seeds (std 0.006 vs 0.023). This is an honest negative result, reported as is.
- MVTec tile is an easy target (almost 1.0 with one image), so harder targets are planned to stress the method.

### Defect descriptions with a vision LLM (notebook 04)

PatchCore flags the part; Gemini 3.1 Flash-Lite (free tier) names the defect type from a closed list per product.
Balanced test: 6 images per defect type, 19 types across metal_nut, screw, tile and wood (114 images).

| Metric | Photo only | Photo + red box + zoom |
|---|---|---|
| Defect type accuracy (chance = 21%) | 61.4% | **64.0%** |
| Macro-F1 | 0.57 | **0.61** |
| Answered "other" | 2.6% | 14.9% |
| Valid JSON | 100% | 100% |
| Seconds per call | 4.7 | 5.1 |

| Product | Photo only | Box + zoom | Chance |
|---|---|---|---|
| screw | 53% | **70%** | 20% |
| wood | 60% | 63% | 20% |
| tile | **77%** | 70% | 20% |
| metal_nut | **54%** | 50% | 25% |

Heatmap peak lands on the real defect in **93.9%** of images (pointing accuracy, no LLM involved).
PatchCore detection AUROC on the same products: metal_nut 1.000, screw 0.973, tile 1.000, wood 0.989.

![Confusion matrices](results/04_confusion.png)

**What the error analysis shows**
- The LLM is about 3x better than chance, but far from perfect: it explains, it never decides pass/fail.
- Zooming helps **local** defects (screw: +17 points) and hurts **global** ones: an upside-down metal nut ("flip")
  is a property of the whole part, so with the zoomed view it answered "other" 6 times out of 6.
- Some types are confused because they look alike or their names overlap: screw thread_top was always called
  thread_side; tile gray_stroke was often called rough.
- Known issue: on wood the threshold calibrated from only 20 normal images gives 37% false alarms on the test
  normals. Planned fix: more held-out normals for calibration.

### Version 2: fixing the errors one by one (notebook 04b)

Same 114 images and heatmaps; only the LLM side changes, one idea per condition.

| Condition | Accuracy | Macro-F1 | Tokens per call |
|---|---|---|---|
| A: v1 prompt, photo only | 61.4% | 0.57 | 1,437 |
| B: v1 prompt, red box + zoom | 64.0% | 0.61 | 1,444 |
| C: **v2 definitions** + "look at the whole part", box + zoom | 71.1% | 0.65 | 1,518 |
| D: v2 + **a normal reference image** to compare with | **77.2%** | **0.74** | 2,629 |

| Defect type (6 images each) | A | B | C | D |
|---|---|---|---|---|
| metal_nut flip (upside down) | 0% | 0% | 0% | **100%** |
| screw thread_top | 17% | 0% | **67%** | 50% |
| screw thread_side | 33% | 67% | **100%** | 67% |
| tile gray_stroke | 17% | 17% | 0% | 17% |

![Confusion matrices, condition D](results/04b_confusion_best.png)

- **Better definitions** (C) fixed most screw thread confusions.
- **A normal reference image** (D) is what fixed "flip": the model can only see "upside down" by comparing with a
  normal part. It costs about 1.7x the tokens of C.
- **Still unsolved:** tile gray_stroke is mostly called "rough". Reported as an open issue.

**Threshold experiment.** Calibrating on 50 normal images instead of 20 did **not** fix wood's false alarms
(37% → 32%). The histogram shows why: normal **test** photos of wood score higher than normal **training** photos,
which is a **data shift**, not a calibration-size problem. For screw and tile, the 50-image threshold caught a few
outlier training images and became too strict (recall 81% → 57% and 100% → 81%). Lesson: a 99th-percentile
threshold is sensitive to outliers; in production, calibrate on recent images from the line and review outliers.

![Normal score shift](results/04b_normal_score_shift.png)

### RAG over maintenance manuals (notebook 05)

34 manual sections (synthetic), 42 operator questions: 38 with a known answer section, 4 the manuals can't answer.
Embeddings: `gemini-embedding-001`.

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 (keywords) | 81.6% | 94.7% | 94.7% | 0.882 |
| BM25 + product filter | 84.2% | 94.7% | 97.4% | 0.900 |
| Dense (embeddings) | **94.7%** | 97.4% | 97.4% | 0.961 |
| Hybrid (BM25 + dense, RRF) | **94.7%** | **97.4%** | **100%** | **0.966** |

- Embeddings beat keywords on paraphrased questions ("wrong side facing up" vs the "flipped nut" section).
- The product filter helps BM25 but makes no difference for dense or hybrid here, because the embeddings already
  tell the product lines apart.

Answers (top 3 sections, hybrid retrieval, Gemini 3.1 Flash-Lite), all 42 questions scored, 0 failed calls:

| Metric | Value |
|---|---|
| Answered when the manuals contain the answer | **97.4%** |
| Said "not answerable" for the 4 questions the manuals can't answer | **100%** |
| Cited a correct section | **97.4%** |
| Answers citing a section it wasn't given (invented source) | **0** |
| Time / tokens per answer | 4.0 s / 540 tokens |

### The agent (notebook 06)

**Inspection workflow** on 6 parts (4 defective, 2 normal):

| Part | Verdict | Defect type named | Severity (QP-02) | Cited | LLM calls | Seconds |
|---|---|---|---|---|---|---|
| metal_nut, flip | DEFECT | color (wrong) | low | MN-02 | 2 | 14.5 |
| screw, thread_top | DEFECT | thread_top | high | SC-05 | 2 | 11.6 |
| tile, crack | DEFECT | crack | high | TL-01 | 2 | 12.7 |
| wood, scratch | DEFECT | scratch | medium | WD-05 | 2 | 11.4 |
| metal_nut, normal | PASS | | | | **0** | 0.3 |
| tile, normal | PASS | | | | **0** | 0.1 |

- All six pass/fail decisions were correct; 3 of 4 defect types were named correctly. The flipped nut was called
  "color", so the advice cited the stain section: a reminder that the description step is ~77% accurate and the
  report must show its confidence.
- Normal parts cost **zero LLM calls** and take a fraction of a second; a defect report takes about 12.5 s.
- The recurring-defect rule (QP-03) raised the stop-the-line alert on the third flag within 8 hours.

**Chat agent**: **12 / 12** requests handled correctly, on average 1.9 LLM calls and 9.5 s per request.
It chose suitable tools for 9 questions (manuals, incident statistics, read-only SQL, image inspection, onboarding),
refused to approve a model and to delete data (citing QP-06), and answered an off-topic question without tools.

**New line with human approval**: from **5 normal images**, the agent set up a KSDD2 "steel strip" line:
AUROC **0.924**, 70% of defects caught with **0 false alarms** on 100 held-out images, in 11 s. The model stayed
*pending* until approved by a named person (Ali Haider), as QP-06 requires.

## Quick start (macOS, Apple Silicon)

```bash
git clone https://github.com/<your-username>/defect-copilot.git
cd defect-copilot
conda create -n defect-copilot python=3.11 -y
conda activate defect-copilot
pip install -e ".[notebooks,dev]"
pytest -q                      # 5 tests, no data needed
```

Then download the datasets (see [`data/README.md`](data/README.md)) and open the notebooks in VS Code,
choosing the `defect-copilot` Python kernel.

## Run the web app

```bash
pip install -e ".[app]"
defect-copilot-app --root .          # then open http://127.0.0.1:7860
```

Tabs: **Inspect** (photo → verdict, heatmap and full report), **Ask the agent** (chat; shows the tools used and
sources), **Models** (onboard a new line from a few images; approve or reject as a named person), **About**.
The app needs the PatchCore models created by notebook 04 (`models/mvtec_*`) and an LLM set in `.env`.

### With Docker

```bash
docker build -t defect-copilot .
docker run --rm -p 7860:7860 --env-file .env \
  -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" -v "$PWD/results:/app/results" defect-copilot
```

Data, models and results are mounted, not copied into the image, and the API key is passed with `--env-file`,
never baked in. Give Docker Desktop at least 4 GB of memory.

## Choosing the LLM (free or paid)

The project talks to every model through one small interface (`src/defect_copilot/llm/client.py`).

| Option | Cost | Setup |
|---|---|---|
| **Gemini, free tier (recommended on an 8 GB laptop)** | free, rate-limited | Free key from [Google AI Studio](https://aistudio.google.com/apikey). Copy `.env.example` to `.env` and paste the key |
| Ollama, local | free | Install [Ollama](https://ollama.com), `ollama pull qwen2.5vl:3b`, set `DEFECT_COPILOT_LLM=ollama` in `.env` |
| Claude (Anthropic) | paid per token | `pip install -e ".[cloud]"`, set `DEFECT_COPILOT_LLM=anthropic` and `ANTHROPIC_API_KEY` in `.env` |
| OpenAI | paid per token | `pip install -e ".[cloud]"`, set `DEFECT_COPILOT_LLM=openai`, `OPENAI_API_KEY`, `OPENAI_MODEL` in `.env` |

Note: on Gemini's free tier Google may use prompts to improve its products. That is fine for public datasets like
MVTec, but a real factory would use a paid tier or a local model for confidential images.

Settings live in `.env` (git-ignored, so keys never reach GitHub). Every LLM call records its latency and token
counts, so notebooks can compare quality, speed and cost between providers.

## Repository layout

```
src/defect_copilot/vision/   PatchCore, feature extractor, data loaders, metrics, few-shot experiment, heatmap region facts
src/defect_copilot/llm/      one client for Ollama, Claude and OpenAI (JSON output, retries, usage tracking)
src/defect_copilot/describe.py  defect description step (closed list of defect types per product, v1 and v2)
src/defect_copilot/eval_descriptions.py  reusable evaluation of the description step (resumable cache)
src/defect_copilot/rag/      knowledge-base loader, BM25, embedding and hybrid retrieval, cited answers
src/defect_copilot/agent/    tools, the fixed inspection workflow, and the ReAct chat agent
src/defect_copilot/store.py  SQLite: incident history + inspection log; read-only SQL for the agent
src/defect_copilot/registry.py  model registry: the agent proposes, a named person approves
src/defect_copilot/app.py    Gradio web app (handlers are plain functions, tested without a browser)
knowledge/                   synthetic manuals, 42 evaluation questions, synthetic incident log (168 incidents)
notebooks/                   numbered, explained notebooks (generated by tools/build_notebooks.py)
docs/                        research gap report, demo video script
tests/                       fast tests with synthetic data (run in CI)
data/                        datasets (not committed; licences in data/README.md)
results/                     metrics JSON and figures produced by the notebooks
```

## Datasets and licences

KolektorSDD2 and MVTec AD are licensed **CC BY-NC-SA 4.0** (non-commercial). They are not redistributed here.
Code in this repository is MIT licensed.

## Author

Ali Haider, MSc Computer Engineering (Robotics and Smart Industry), University of Verona.
The few-shot adaptation idea builds on my MSc thesis on fast domain adaptation for anomaly detection on
industrial surface images.

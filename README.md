# Industrial Defect Copilot

**An AI assistant for visual quality inspection that adapts to a new production line from a few images,
explains defects, and recommends fixes from the factory's own documents, with a human in the loop.**

> Status: work in progress. Phase 1 (vision + few-shot adaptation) is done with measured results below;
> the LLM layers are being built.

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
| Causes and fixes | **RAG** over maintenance manuals and incident history, with citations | Answers must be traceable to a source |
| Orchestration | **Agent** with tools (inspect, adapt, search, query log, write report) | One assistant for the operator |
| Runs on | A MacBook (Apple MPS / CPU), local LLMs via Ollama, Claude/OpenAI optional | No GPU server needed |

## Architecture

```
image ──► PatchCore (score, heatmap) ──► threshold ──► PASS
                                                  └──► DEFECT ──► vision LLM description
                                                                   │
operator ◄── report + chat ◄── agent ◄── RAG (manuals, incidents) ─┘
   │
   └── "new line, here are 10 normal images" ──► adaptation tool ──► AUROC check ──► human approval ──► new model
```

## Roadmap

- [x] Research and gap report
- [x] PatchCore from scratch (plain PyTorch, runs on M1) + tests + CI
- [x] Notebooks 01–03: data exploration, baseline, few-shot adaptation experiment
- [x] Notebook 04: vision LLM defect descriptions (code ready, local results pending), evaluated against MVTec defect types
- [ ] Notebook 05: RAG knowledge base (manuals + incident log) with retrieval evaluation
- [ ] Notebook 06: agent with tools and human approval
- [ ] Notebook 07: end-to-end evaluation (accuracy, latency, cost)
- [ ] Gradio app, FastAPI, Docker, demo video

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

## Choosing the LLM (free or paid)

The project talks to every model through one small interface (`src/defect_copilot/llm/client.py`).

| Option | Cost | Setup |
|---|---|---|
| **Ollama, local (default)** | free | Install [Ollama](https://ollama.com), then `ollama pull qwen2.5vl:3b` and `ollama pull nomic-embed-text` |
| Claude (Anthropic) | paid per token | `pip install -e ".[cloud]"`, then `export DEFECT_COPILOT_LLM=anthropic` and `export ANTHROPIC_API_KEY=...` |
| OpenAI | paid per token | `pip install -e ".[cloud]"`, then `export DEFECT_COPILOT_LLM=openai`, `OPENAI_API_KEY=...` and `OPENAI_MODEL=<a vision model>` |

Set the variables in the terminal **before** starting Jupyter or VS Code. Every LLM call records its latency
and token counts, so notebooks can compare quality, speed and cost between providers.

## Repository layout

```
src/defect_copilot/vision/   PatchCore, feature extractor, data loaders, metrics, few-shot experiment, heatmap region facts
src/defect_copilot/llm/      one client for Ollama, Claude and OpenAI (JSON output, retries, usage tracking)
src/defect_copilot/describe.py  defect description step (closed list of defect types per product)
notebooks/                   numbered, explained notebooks (generated by tools/build_notebooks.py)
docs/                        research and design documents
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

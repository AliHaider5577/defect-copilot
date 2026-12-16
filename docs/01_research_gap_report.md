# Research and gap report

_Written: 16 Dec 2026. Purpose: understand what already exists for "LLM + industrial anomaly detection", find the weak points, and decide what this project does differently._

## 1. What already exists

| Project | What it is | Strength | Weak points for real factory use |
|---|---|---|---|
| **AnomalyGPT** (CASIA, AAAI 2024) — `CASIA-IVA-Lab/AnomalyGPT` | Vision-language model (ImageBind + Vicuna-7B via PandaGPT) fine-tuned to say if an image is anomalous and where | First to put an LLM directly on IAD, multi-turn chat, few-shot in-context | Heavy GPU setup (trained on 2x RTX 3090), old base models, several separate checkpoints to download, ~60 open issues. The LLM itself makes the pass/fail decision. No factory knowledge, no maintenance advice. |
| **Myriad** (2023–2025) — `tzjtatata/Myriad` | Large multimodal model that uses classic IAD models as "vision experts" and feeds their anomaly maps to the LLM | Good idea: expert detector + LLM | Still a trained 7B research model, GPU-bound, no actions or knowledge base. Even with expert maps, accuracy on hard sets is around 60%. |
| **AD-Copilot** (2026) — `jam-cc/AD-Copilot` | Qwen2.5-VL-7B fine-tuned for inspection with visual in-context comparison | Strong benchmark results, Apache 2.0, HF demo | It is a *model*, not a system: no RAG, no maintenance knowledge, no agent, no deployment story. Needs a CUDA GPU (flash-attn). |
| **MMAD benchmark** (ICLR 2025) — `jam-cc/MMAD` | 39k questions over 8k industrial images to test MLLMs as inspectors | Shows clearly how good general MLLMs are | Main finding: even the best commercial MLLMs reach only about 74–75% average accuracy — far below what a factory needs. |
| **VELM — "Detect, Classify, Act"** (2025) | Classic unsupervised detector first, LLM only classifies the defect type afterwards | Closest to our design, fast | Research code focused on classification; no knowledge base, no actions, no adaptation workflow. |
| **AutoIAD, AD-Agent, DMAIC-IAD** (2025–2026) | Multi-agent LLM systems that *write and train* anomaly detection pipelines | Good agent engineering | They automate the ML engineer's job (building models), not the operator's job (inspecting, explaining, fixing). |

## 2. The gaps (what nobody gives you in one repo)

1. **The LLM decides pass/fail.** In AnomalyGPT-style systems a language model says "defect / no defect". That is not measurable or repeatable enough for quality control, and MMAD shows MLLMs are still far from industrial accuracy.
2. **GPU-only research code.** Almost everything assumes a CUDA GPU and 7B+ fine-tuned weights. A small factory or a laptop can't run it.
3. **No "new product line" story.** Real lines change products. Existing copilots are trained once; none offers a simple, measured workflow to adapt to a new line from a few normal images.
4. **Detection stops at the heatmap.** Nobody connects the defect to the factory's own manuals, past incidents and recommended fixes, with citations.
5. **No engineering around the model.** Missing: evaluation of each layer, cost/latency tracking, human approval, tests, CI, Docker, a usable UI.
6. **Fragile dependencies.** Research repos pin old libraries; even anomalib's API changed across 2.x releases and its automatic MVTec download currently returns 404.

## 3. Our answer (design decisions)

| Gap | Decision in this project |
|---|---|
| LLM decides pass/fail | **PatchCore decides, with a calibrated threshold. The LLM only explains, retrieves and acts.** Every pass/fail result is reproducible. |
| GPU-only | Runs on a **MacBook M1** (Apple MPS or CPU). PatchCore written in plain PyTorch, small backbone option. Local LLMs via Ollama; Claude/OpenAI optional with one setting. |
| No new-line story | **Few-shot domain adaptation tool** (from the author's MSc thesis idea): give 1–20 normal images of a new surface, the system adapts, reports AUROC vs. number of shots, and waits for **human approval** before using the new model. |
| Stops at heatmap | **RAG over maintenance manuals + incident history**, every recommendation cites its source; SQL questions over the inspection log. |
| No engineering | Evaluation notebook for every layer (AUROC, few-shot curve, defect-type accuracy, retrieval recall, faithfulness, tool-call accuracy, latency, cost), tests, GitHub Actions, Docker, Gradio UI, FastAPI. |
| Fragile deps | Own small PatchCore implementation (~200 lines, easy to explain in interviews) instead of depending on a fast-moving library; versions pinned. |

## 4. Datasets (all free for non-commercial / portfolio use)

| Dataset | Use | Licence | Size |
|---|---|---|---|
| **KolektorSDD2 (KSDD2)** | Main real production surface (from the thesis) | CC BY-NC-SA 4.0 | ~0.8 GB |
| **MVTec AD** — selected categories (tile, metal_nut, screw, wood) | Second and third domains, defect-type labels for LLM evaluation | CC BY-NC-SA 4.0 | per category, ~0.1–0.6 GB each |
| **VisA** — optional (e.g. pcb1) | Extra "new product line" for the adaptation demo | CC BY 4.0 | full tar ~1.8 GB |
| **Maintenance knowledge base** | Written for this project, clearly marked as synthetic | MIT (ours) | small |

## 5. What "done" looks like

- A GitHub repo with numbered notebooks that teach each step, plus `src/` code used by the app.
- A Gradio demo: upload image → verdict + heatmap → cited maintenance report → follow-up chat → "onboard new line" workflow with approval.
- A results section with real measured numbers (no invented figures).

## Sources
- AnomalyGPT: https://github.com/CASIA-IVA-Lab/AnomalyGPT
- Myriad: https://arxiv.org/abs/2310.19070
- AD-Copilot: https://github.com/jam-cc/AD-Copilot
- MMAD: https://arxiv.org/abs/2410.09453
- VELM: https://arxiv.org/abs/2505.02626
- AutoIAD: https://arxiv.org/abs/2508.05503 · AD-Agent: https://arxiv.org/abs/2505.12594
- KSDD2: https://www.vicos.si/resources/kolektorsdd2/
- MVTec AD: https://www.mvtec.com/company/research/datasets/mvtec-ad
- VisA: https://registry.opendata.aws/visa/
- anomalib on PyPI (download note): https://pypi.org/project/anomalib/

"""Gradio web app for the Industrial Defect Copilot.

Tabs:
  Inspect        upload a photo -> verdict, heatmap and the full report (inspection workflow)
  Ask the agent  chat with the tool-using agent (manuals, incident history, read-only SQL)
  Models         onboard a new line (proposes a model) and approve / reject it as a named person
  About          how it works

Run:  defect-copilot-app            (after `pip install -e ".[app]"`)
  or  python -m defect_copilot.app --root .
The handlers are plain functions (no Gradio inside) so they can be tested without a browser.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .agent import ChatAgent, Toolbox, inspect_and_report, to_markdown
from .describe import CATALOGS
from .llm import get_client, load_env_file
from .rag import Retriever, embedder_for, load_chunks
from .registry import ModelRegistry
from .store import Store

BASE_PRODUCTS = list(CATALOGS["v2"])
SAFETY_NOTE = ("PatchCore decides pass/fail with a calibrated threshold. The LLM only describes the defect and "
               "writes advice from the manuals; check the cited sections. Model changes need human approval.")


# ---------------- setup ----------------
def build_toolbox(root: str | Path) -> Toolbox:
    root = Path(root).resolve()
    load_env_file(root)
    client = get_client(os.environ.get("DEFECT_COPILOT_LLM", "ollama"))
    embed, embed_model = embedder_for(client)
    retriever = Retriever(load_chunks(root / "knowledge" / "manuals"), embed=embed, embed_model=embed_model,
                          cache_path=root / "results" / "05_embeddings.json")
    store = Store(root / "results" / "copilot_app.db", root / "knowledge" / "incidents.csv")
    registry = ModelRegistry(root / "models" / "registry.json")
    return Toolbox(root, client, retriever, store, registry)


def products(tb: Toolbox) -> list[str]:
    """Base products plus any new line a person has approved."""
    approved = sorted({m["product"] for m in tb.registry.models.values() if m["status"] == "approved"})
    return BASE_PRODUCTS + [p for p in approved if p not in BASE_PRODUCTS]


def example_images(root: Path) -> list[list[str]]:
    picks = [("metal_nut", "scratch", "MN-1"), ("screw", "thread_top", "SC-1"), ("tile", "crack", "TL-1"),
             ("wood", "scratch", "WD-1"), ("tile", "good", "TL-1")]
    out = []
    for product, folder, line in picks:
        files = sorted((root / "data" / "mvtec_ad" / product / "test" / folder).glob("*.png"))
        if files:
            out.append([str(files[0]), product, line])
    return out


# ---------------- handlers (plain Python, testable) ----------------
def run_inspection(tb: Toolbox, image_path: str | None, product: str, line: str):
    """-> (report markdown, heatmap image or None, report dict)"""
    if not image_path:
        return "Upload a photo first.", None, {}
    line = (line or "LINE-1").strip()
    tb._detectors.pop(product, None)  # pick up a newly approved model
    if product in CATALOGS["v2"]:
        report = inspect_and_report(tb, image_path, product, line)
        md = to_markdown(report)
    else:  # an onboarded line: no defect catalogue or manual yet, so only the verdict
        insp = tb.inspect_image(image_path, product)
        report = {"inspection": insp}
        md = (f"### Inspection: {product} on line {line}\n\n**Verdict: {insp['verdict']}** "
              f"(anomaly score {insp['score']} vs threshold {insp['threshold']})\n\n"
              "This line was onboarded from a few images; defect types and a manual are not set up yet.")
    return md + f"\n\n---\n*{SAFETY_NOTE}*", tb.heatmap(image_path, product), report


def agent_reply(agent: ChatAgent, message: str, history: list[dict]) -> list[dict]:
    history = list(history or [])
    if not message or not message.strip():
        return history
    out = agent.ask(message.strip())
    details = []
    if out["tools_used"]:
        details.append("Tools: " + " → ".join(out["tools_used"]))
    if out["sources"]:
        details.append("Sources: " + ", ".join(out["sources"]))
    details.append(f"{out['llm_calls']} LLM calls, {out['seconds']} s")
    answer = out["answer"] + "\n\n<sub>" + " | ".join(details) + "</sub>"
    return history + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]


def models_table(tb: Toolbox) -> list[list]:
    rows = []
    for m in sorted(tb.registry.models.values(), key=lambda m: m["proposed_at"], reverse=True):
        x = m["metrics"]
        rows.append([m["model_id"], m["product"], m["status"], x.get("auroc"), x.get("recall_defects"),
                     x.get("false_alarm_rate"), x.get("k_shots"), m["proposed_by"], m["decided_by"] or ""])
    return rows


def onboard(tb: Toolbox, line_name: str, k_shots: int) -> tuple[str, list[list]]:
    name = (line_name or "").strip().replace(" ", "_")
    if not name:
        return "Give the new line a name.", models_table(tb)
    out = tb.onboard_new_line(name, "ksdd2", int(k_shots))
    if "error" in out:
        return out["error"], models_table(tb)
    m = out["metrics"]
    msg = (f"Proposed model **{out['model_id']}** (status: pending). AUROC {m['auroc']}, defects caught "
           f"{m['recall_defects']:.0%}, false alarms {m['false_alarm_rate']:.0%} on {m['eval_images']} held-out images. "
           "A quality engineer must approve it before it is used.")
    return msg, models_table(tb)


def decide(tb: Toolbox, model_id: str, approver: str, decision: str, reason: str = "") -> tuple[str, list[list]]:
    model_id, approver = (model_id or "").strip(), (approver or "").strip()
    if model_id not in tb.registry.models:
        return "Unknown model id. Copy it from the table.", models_table(tb)
    try:
        if decision == "approve":
            e = tb.registry.approve(model_id, approver)
        else:
            e = tb.registry.reject(model_id, approver, reason)
    except (PermissionError, ValueError) as err:
        return f"Not done: {err}", models_table(tb)
    return f"{model_id} {e['status']} by {e['decided_by']} at {e['decided_at']}.", models_table(tb)


# ---------------- UI ----------------
ABOUT = """
### How it works
1. **PatchCore** (written from scratch, runs on a laptop) compares the photo with normal parts and gives a score
   and a heatmap. A threshold calibrated on normal images decides **PASS / DEFECT**.
2. For a defect, a **vision LLM** names the defect type from a fixed list, comparing with a normal reference part.
3. **Severity** follows the quality procedure QP-02 (a fixed table, not the LLM).
4. **RAG** finds the likely causes and actions in the maintenance manuals and cites the sections.
5. **SQL** over the incident history shows how often this happened on the line, and rule QP-03 raises a
   stop-the-line alert after three flags of the same type within 8 hours.
6. New lines are onboarded from a few normal images; the model stays **pending until a person approves it**.

Manuals and incident data are **synthetic**, written for this demo. Images: MVTec AD and KolektorSDD2
(CC BY-NC-SA 4.0, non-commercial). Code: MIT. Source and measured results: see the repository README.
"""


def build_ui(tb: Toolbox):
    import gradio as gr

    agent = ChatAgent(tb.client, tb, max_steps=5)
    with gr.Blocks(title="Industrial Defect Copilot") as demo:
        gr.Markdown("# Industrial Defect Copilot\nFew-shot anomaly detection with an LLM agent, RAG and human approval.")
        with gr.Tab("Inspect"):
            with gr.Row():
                with gr.Column(scale=1):
                    img = gr.Image(type="filepath", label="Photo of the part")
                    product = gr.Dropdown(products(tb), value="tile", label="Product")
                    line = gr.Textbox("TL-1", label="Production line")
                    btn = gr.Button("Inspect", variant="primary")
                    ex = example_images(tb.root)
                    if ex:
                        gr.Examples(ex, inputs=[img, product, line], label="Examples (MVTec AD test images)")
                with gr.Column(scale=1):
                    heat = gr.Image(label="Heatmap (red = unusual)", interactive=False)
                    report_md = gr.Markdown()
            raw = gr.JSON(label="Full report (JSON)", visible=False)
            btn.click(lambda i, p, ln: run_inspection(tb, i, p, ln), [img, product, line], [report_md, heat, raw],
                      api_name="inspect")

        with gr.Tab("Ask the agent"):
            chat = gr.Chatbot(height=460, label="Copilot")
            msg = gr.Textbox(placeholder="Has line MN-2 had flipped nuts recently? What should I check first?",
                             label="Your question")
            gr.Examples(["How many flip incidents did line MN-2 have in the last 60 days, and why?",
                         "What should I do with a part the camera rejected but that looks fine to me?",
                         "Which production line had the most downtime?",
                         "What feeder amplitude should the metal nut bowl feeder run at?"], inputs=msg)
            msg.submit(lambda m, h: (agent_reply(agent, m, h), ""), [msg, chat], [chat, msg], api_name="ask")

        with gr.Tab("Models"):
            gr.Markdown("**Onboard a new line** (demo: KolektorSDD2 steel strips). The agent proposes; "
                        "a named person approves.")
            with gr.Row():
                new_name = gr.Textbox("steel_strip", label="New line name")
                k = gr.Slider(1, 20, value=5, step=1, label="Normal images to use (k)")
                ob = gr.Button("Propose model")
            ob_msg = gr.Markdown()
            table = gr.Dataframe(models_table(tb), headers=["model_id", "line", "status", "AUROC", "recall",
                                                            "false alarms", "k", "proposed by", "decided by"],
                                 interactive=False)
            with gr.Row():
                mid = gr.Textbox(label="Model id")
                who = gr.Textbox(label="Your name (approver)")
                why = gr.Textbox(label="Reason (for reject)")
            with gr.Row():
                ok = gr.Button("Approve", variant="primary")
                no = gr.Button("Reject")
            dec_msg = gr.Markdown()
            ob.click(lambda n, kk: onboard(tb, n, kk), [new_name, k], [ob_msg, table], api_name="propose_model")
            ok.click(lambda a, b, c: decide(tb, a, b, "approve", c), [mid, who, why], [dec_msg, table], api_name=False)
            no.click(lambda a, b, c: decide(tb, a, b, "reject", c), [mid, who, why], [dec_msg, table], api_name=False)

        with gr.Tab("About"):
            gr.Markdown(ABOUT)
    return demo


def main(argv=None):
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage statistics sent to Gradio
    ap = argparse.ArgumentParser(description="Industrial Defect Copilot web app")
    ap.add_argument("--root", default=".", help="project folder (with data/, models/, knowledge/, results/)")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = ap.parse_args(argv)
    tb = build_toolbox(args.root)
    build_ui(tb).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()

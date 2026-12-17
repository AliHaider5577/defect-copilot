"""The inspection workflow: a FIXED sequence of steps for every image.

Why a fixed workflow and not a free agent here? The main path runs on every part, so it must be predictable,
fast and testable. An LLM only fills two steps (naming the defect, writing the advice). The free agent
(chat.py) is used for open questions, where flexibility matters more than predictability.

Steps: inspect -> (if defect) describe -> severity (policy table) -> manuals (RAG) -> incident history (SQL)
-> recurring-defect rule QP-03 -> log -> report.
"""

from __future__ import annotations

import time

from ..describe import CATALOGS
from ..rag import answer_question
from ..rag.kb import Chunk
from .tools import Toolbox


def inspect_and_report(tb: Toolbox, image_path: str, product: str, line: str, now: str | None = None) -> dict:
    timings, llm_calls = {}, 0
    t = time.time()
    insp = tb.inspect_image(image_path, product)
    timings["inspect"] = round(time.time() - t, 2)
    report = {"image": image_path, "product": product, "line": line, "inspection": insp}

    if insp["verdict"] == "PASS":
        tb.store.log_inspection(line, product, image_path, insp["score"], insp["threshold"], "PASS", time=now)
        report.update(timings=timings, llm_calls=0)
        return report

    t = time.time()
    desc = tb.describe(image_path, product)
    llm_calls += 1
    timings["describe"] = round(time.time() - t, 2)
    dtype = desc["defect_type"] if desc["defect_type"] not in (None, "other") else None

    t = time.time()
    definition = CATALOGS["v2"][product].get(dtype, "an unknown defect") if dtype else "an unclassified defect"
    question = (f"A {product.replace('_', ' ')} was flagged with defect type '{dtype or 'unknown'}' ({definition}). "
                "What are the likely causes, what should be checked, and what corrective actions apply?")
    sections = tb.search_manuals(question, product=product, k=3)
    chunks = [Chunk(s["id"], s["product"], "", "", s["text"]) for s in sections]
    advice, _ = answer_question(tb.client, question, chunks,
                                context=f"location {desc['location']}, area {desc['area_percent']}%")
    llm_calls += 1
    timings["manuals"] = round(time.time() - t, 2)

    t = time.time()
    history = tb.incident_summary(product, dtype, line, days=90) if dtype else None
    timings["history"] = round(time.time() - t, 2)

    tb.store.log_inspection(line, product, image_path, insp["score"], insp["threshold"], "DEFECT", dtype,
                            desc["severity"], time=now)
    flags = tb.store.recent_flags(line, dtype, hours=8, now=now) if dtype else 0
    recurring = flags >= 3

    report.update(description=desc, advice=advice, history=history,
                  recurring={"flags_last_8h": flags, "stop_line": recurring,
                             "rule": "QP-03: 3 flags of the same type within 8 hours -> stop the line and start RCA"},
                  timings=timings, llm_calls=llm_calls)
    return report


def to_markdown(r: dict) -> str:
    i = r["inspection"]
    lines = [f"### Inspection report: {r['product'].replace('_', ' ')} on line {r['line']}",
             f"**Verdict: {i['verdict']}** (anomaly score {i['score']} vs threshold {i['threshold']})"]
    if i["verdict"] == "PASS":
        return "\n\n".join(lines)
    d, a = r["description"], r["advice"]
    lines += [
        f"**Defect:** {d['defect_type']} ({d['confidence']} confidence), severity **{d['severity']}** "
        f"(QP-02) | location {d['location']}, {d['area_percent']}% of the image",
        f"**What it looks like:** {d['visual_description']}",
        f"**Likely causes and actions** (sources: {', '.join(a['citations']) or 'none'}):\n{a['answer']}",
    ]
    h = r.get("history")
    if h:
        causes = "; ".join(f"{c['root_cause']} ({c['count']}x, {c['manual_section']})" for c in h["top_root_causes"])
        lines.append(f"**History on {r['line']}, last 90 days:** {h['incidents']} incidents of this type, "
                     f"last on {h['last_incident']}. Top causes: {causes or 'none recorded'}")
    rec = r["recurring"]
    if rec["stop_line"]:
        lines.append(f"**ALERT: {rec['flags_last_8h']} flags of this type in 8 hours. Stop the line and start a root "
                     "cause analysis (QP-03).**")
    else:
        lines.append(f"Recurring check: {rec['flags_last_8h']} flag(s) of this type in the last 8 hours (limit 3).")
    lines.append("Next step for the operator: quarantine the part (QP-01).")
    return "\n\n".join(lines)

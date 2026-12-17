"""Answer a question from retrieved sections, with citations we can CHECK.

Rules given to the LLM: use only the provided sections, cite their IDs, and say "not answerable" if they
don't contain the answer. Then code verifies the citations, so a made-up source is caught automatically.
"""

from __future__ import annotations

from ..llm.client import LLMClient, LLMResult
from .kb import Chunk

SYSTEM = ("You are a maintenance assistant in a factory. Answer ONLY from the provided manual sections. "
          "Never use outside knowledge. If the sections do not contain the answer, say so.")

SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answerable", "answer", "citations"],
}


def build_prompt(question: str, chunks: list[Chunk], context: str = "") -> str:
    sections = "\n\n".join(f"[{c.id}] {c.text}" for c in chunks)
    ctx = f"\nContext from the inspection system: {context}\n" if context else ""
    return f"""Manual sections:
{sections}
{ctx}
Question: {question}

Return JSON:
- answerable: true only if the sections above contain the answer
- answer: a short, practical answer (max 80 words) based only on the sections; if not answerable, say what is missing
- citations: the section IDs you used, e.g. ["MN-03"]; empty if not answerable"""


def answer_question(client: LLMClient, question: str, chunks: list[Chunk], context: str = "") -> tuple[dict, LLMResult]:
    allowed = {c.id for c in chunks}

    def validate(d):
        if not isinstance(d.get("citations"), list):
            return "citations must be a list"
        if d.get("answerable") and not d["citations"]:
            return "an answerable question needs at least one citation"
        return None

    res = client.chat_json(build_prompt(question, chunks, context), schema=SCHEMA, validate=validate, system=SYSTEM)
    d = res.data or {}
    cites = [str(c).strip("[] ") for c in d.get("citations", [])]
    out = {
        "answerable": bool(d.get("answerable")),
        "answer": d.get("answer"),
        "citations": cites,
        "invalid_citations": [c for c in cites if c not in allowed],  # cited something it wasn't given
        "retrieved": [c.id for c in chunks],
        "llm_ok": res.data is not None,
        "seconds": round(res.seconds, 2),
        "tokens": res.input_tokens + res.output_tokens,
    }
    return out, res

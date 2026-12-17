"""RAG tests with the real knowledge base and a fake (bag-of-words) embedding, no API calls."""
import json
from pathlib import Path

import numpy as np

from defect_copilot.llm.client import LLMClient
from defect_copilot.rag import Retriever, answer_question, load_chunks, load_questions, retrieval_metrics, tokenize

KB = Path(__file__).resolve().parents[1] / "knowledge"


def fake_embed(texts, kind):
    vocab = sorted({w for c in load_chunks(KB / "manuals") for w in tokenize(c.text)})
    index = {w: i for i, w in enumerate(vocab)}
    out = []
    for t in texts:
        v = np.zeros(len(vocab))
        for w in tokenize(t):
            if w in index:
                v[index[w]] += 1
        out.append(v.tolist())
    return out


def test_knowledge_base_and_questions_are_consistent():
    chunks = load_chunks(KB / "manuals")
    ids = {c.id for c in chunks}
    assert len(chunks) == 34 and {"MN-03", "SC-05", "TL-03", "WD-01", "QP-06"} <= ids
    qs = load_questions(KB / "eval_questions.jsonl")
    assert all(g in ids for q in qs for g in q["gold"])
    assert sum(1 for q in qs if not q["gold"]) == 4


def test_product_filter_and_methods(tmp_path):
    chunks = load_chunks(KB / "manuals")
    r = Retriever(chunks, embed=fake_embed, embed_model="fake", cache_path=tmp_path / "emb.json")
    res = r.search("scratch line", k=5, method="bm25", product="wood")
    assert all(c.product in ("wood", "all") for c in res) and res[0].id == "WD-05"
    for method in ("bm25", "dense", "hybrid"):
        m = retrieval_metrics(r, load_questions(KB / "eval_questions.jsonl"), method, use_filter=True)
        assert m["n"] == 38 and 0 <= m["mrr"] <= 1
    assert (tmp_path / "emb.json").exists()  # embeddings cached on disk


class FakeLLM(LLMClient):
    provider = "fake"

    def __init__(self, reply):
        super().__init__("m", max_retries=0)
        self.reply, self.prompt = reply, ""

    def _call(self, prompt, images, schema, system):
        self.prompt = prompt
        return json.dumps(self.reply), 100, 10


def test_answer_flags_invented_citations():
    chunks = load_chunks(KB / "manuals")[:3]
    llm = FakeLLM({"answerable": True, "answer": "Check the die.", "citations": ["MN-01", "XX-99"]})
    out, _ = answer_question(llm, "bent nut?", chunks)
    assert out["invalid_citations"] == ["XX-99"] and out["retrieved"] == [c.id for c in chunks]
    assert "[MN-01]" in llm.prompt

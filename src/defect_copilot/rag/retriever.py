"""Three retrievers and a product filter, so we can MEASURE which one works best.

- keyword (BM25): exact words
- dense (embeddings): meaning, works with paraphrases ("wrong side up" ~ "flipped")
- hybrid: both, merged with Reciprocal Rank Fusion (RRF): score = sum over lists of 1 / (60 + rank).
  RRF only uses ranks, so it doesn't matter that BM25 and cosine scores are on different scales.

Product filter: the agent already knows which product line the image came from (PatchCore runs per product),
so it can restrict the search to that line's manual plus the general procedures. Cheap and very effective.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .kb import Chunk

EmbedFn = Callable[[list[str], str], list[list[float]]]  # (texts, kind) -> vectors; kind = "document" | "query"


def embedder_for(client) -> tuple[EmbedFn, str]:
    """Wrap an LLM client's embed() as (texts, kind) -> vectors, with each provider's recommended hints."""
    if client.provider == "gemini":
        model = __import__("os").environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")

        def fn(texts, kind):
            task = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
            return client.embed(texts, model=model, task_type=task)

        return fn, f"gemini:{model}"
    if client.provider == "ollama":
        def fn(texts, kind):  # nomic-embed-text expects these prefixes
            prefix = "search_query: " if kind == "query" else "search_document: "
            return client.embed([prefix + t for t in texts])

        return fn, "ollama:nomic-embed-text"
    raise ValueError(f"No embedding support for provider {client.provider!r}; use gemini or ollama for embeddings.")


class EmbeddingCache:
    """Saves vectors on disk so the same text is never embedded (and paid for) twice."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.data: dict[str, list[float]] = {}
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text())

    @staticmethod
    def key(model: str, kind: str, text: str) -> str:
        return hashlib.sha1(f"{model}|{kind}|{text}".encode()).hexdigest()

    def get_many(self, embed: EmbedFn, model: str, texts: list[str], kind: str) -> np.ndarray:
        keys = [self.key(model, kind, t) for t in texts]
        missing = [t for k, t in zip(keys, texts) if k not in self.data]
        if missing:
            for k, v in zip([self.key(model, kind, t) for t in missing], embed(missing, kind)):
                self.data[k] = v
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.data))
        v = np.array([self.data[k] for k in keys], dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class Retriever:
    def __init__(self, chunks: list[Chunk], embed: EmbedFn | None = None, embed_model: str = "",
                 cache_path: str | Path | None = None):
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])
        self.embed, self.embed_model = embed, embed_model
        self.cache = EmbeddingCache(cache_path)
        self.doc_vecs = (self.cache.get_many(embed, embed_model, [c.text for c in chunks], "document")
                         if embed else None)

    def _allowed(self, product: str | None) -> np.ndarray:
        if not product:
            return np.ones(len(self.chunks), dtype=bool)
        return np.array([c.product in (product, "all") for c in self.chunks])

    def _rank(self, scores: np.ndarray, allowed: np.ndarray) -> list[int]:
        scores = np.where(allowed, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order if allowed[i]]

    def search(self, query: str, k: int = 3, method: str = "hybrid", product: str | None = None) -> list[Chunk]:
        allowed = self._allowed(product)
        if method == "bm25":
            ranked = self._rank(np.array(self.bm25.scores(query)), allowed)
        elif method in ("dense", "hybrid"):
            if self.doc_vecs is None:
                raise ValueError("Dense/hybrid search needs an embedding function.")
            q = self.cache.get_many(self.embed, self.embed_model, [query], "query")[0]
            dense = self._rank(self.doc_vecs @ q, allowed)
            if method == "dense":
                ranked = dense
            else:
                bm = self._rank(np.array(self.bm25.scores(query)), allowed)
                rrf: dict[int, float] = {}
                for lst in (bm, dense):
                    for r, i in enumerate(lst):
                        rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + r + 1)
                ranked = sorted(rrf, key=lambda i: -rrf[i])
        else:
            raise ValueError(f"Unknown method {method!r}")
        return [self.chunks[i] for i in ranked[:k]]


def retrieval_metrics(retriever: Retriever, questions: list[dict], method: str, use_filter: bool,
                      ks=(1, 3, 5)) -> dict:
    """hit@k = a correct section is in the top k. MRR = 1 / rank of the first correct section.
    Questions without an answer in the documents are skipped here (they test the answer step)."""
    hits = {k: 0 for k in ks}
    rr = []
    qs = [q for q in questions if q["gold"]]
    for q in qs:
        res = retriever.search(q["question"], k=max(ks), method=method,
                               product=q["product"] if use_filter else None)
        ids = [c.id for c in res]
        ranks = [ids.index(g) + 1 for g in q["gold"] if g in ids]
        first = min(ranks) if ranks else None
        for k in ks:
            hits[k] += int(first is not None and first <= k)
        rr.append(1 / first if first else 0.0)
    out = {f"hit@{k}": round(hits[k] / len(qs), 3) for k in ks}
    out["mrr"] = round(float(np.mean(rr)), 3)
    out["n"] = len(qs)
    return out

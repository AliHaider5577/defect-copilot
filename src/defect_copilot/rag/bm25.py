"""BM25 keyword search, about 40 lines, no dependencies.

BM25 scores a document higher when it contains the query's words, especially rare words, and normalises for
document length. It's the classic search-engine ranking and still a strong baseline for technical text with
exact terms (part names, settings like "amplitude").
"""

from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("""a an the and or of to in on at for with is are was were be been it its this that these those
i we you he she they my our your what which who how why when where do does did can could should would will
there their them as by from into after before not no any some all have has had than then so just""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):  # tiny stemmer: scratches/scratched/scratch -> scratch
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out

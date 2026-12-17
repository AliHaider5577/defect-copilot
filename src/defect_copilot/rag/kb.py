"""Load the knowledge base: markdown manuals split into one chunk per `## ID Title` section.

Why split by section and not by a fixed number of characters?
Each section answers one question (one defect type, one procedure). Keeping it whole means a retrieved chunk is
self-contained and its ID (e.g. "MN-03") is a precise citation an operator can look up.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str  # section ID, e.g. "MN-03"
    product: str  # metal_nut, screw, tile, wood or "all" (general procedures)
    doc_id: str
    title: str
    text: str  # heading + body, what gets embedded and shown to the LLM


def _front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith("---"):
        head, _, body = text[3:].partition("\n---")
        for line in head.strip().splitlines():
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
        text = body
    return meta, text


def load_chunks(folder: str | Path) -> list[Chunk]:
    chunks = []
    for path in sorted(Path(folder).glob("*.md")):
        meta, body = _front_matter(path.read_text())
        parts = re.split(r"^## ", body, flags=re.MULTILINE)[1:]
        for part in parts:
            heading, _, content = part.partition("\n")
            cid, _, title = heading.strip().partition(" ")
            text = f"{heading.strip()}\n{content.strip()}"
            chunks.append(Chunk(cid, meta.get("product", "all"), meta.get("doc_id", path.stem), title, text))
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate section IDs in the knowledge base")
    return chunks


def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

"""Defect description: the vision LLM step.

Input: a photo that PatchCore already flagged as defective, plus its heatmap.
Output: a DefectReport that combines
  - measured facts (location, size, number of spots) computed by our own code, and
  - the LLM's answer: which known defect type it looks like + a short visual description.

The LLM chooses from a CLOSED list of defect types for that product (plus "other").
A closed list makes answers checkable against labels and stops the model from inventing names.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .llm.client import LLMClient, LLMResult
from .vision.region import RegionFacts, make_views

# Our own short definitions of the MVTec AD defect types (written for this project).
DEFECT_CATALOG: dict[str, dict[str, str]] = {
    "metal_nut": {
        "bent": "part of the nut's outer edge or a tab is bent out of shape",
        "color": "a stain or area with a different colour on the metal",
        "flip": "the nut is upside down, so the other face is visible",
        "scratch": "a thin scratch line on the metal surface",
    },
    "screw": {
        "manipulated_front": "the tip of the screw is damaged or deformed",
        "scratch_head": "a scratch or dent on the screw head",
        "scratch_neck": "a scratch on the smooth part just below the head",
        "thread_side": "damage on the side of the thread",
        "thread_top": "damage on the top of the thread near the tip",
    },
    "tile": {
        "crack": "a thin crack line through the tile",
        "glue_strip": "a strip of glue or tape-like residue on the surface",
        "gray_stroke": "a grey stroke or smear mark",
        "oil": "a dark oily stain",
        "rough": "an area where the surface texture is rough or damaged",
    },
    "wood": {
        "color": "a spot with a different colour",
        "combined": "several kinds of damage in the same area",
        "hole": "a small hole in the wood",
        "liquid": "a liquid stain or drop mark",
        "scratch": "a scratch line across the grain",
    },
}

SYSTEM = ("You are a quality inspector in a factory. Be precise and brief. "
          "Only describe what you can see. Never invent measurements.")


def defect_schema(types: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "defect_type": {"type": "string", "enum": types + ["other"]},
            "visual_description": {"type": "string"},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        },
        "required": ["defect_type", "visual_description", "confidence"],
    }


def build_prompt(product: str, types: dict[str, str], facts: RegionFacts, view: str) -> str:
    type_lines = "\n".join(f"- {name}: {desc}" for name, desc in types.items())
    if view == "boxed_zoom":
        look = ("The image shows the part on the left with a RED BOX around the area our anomaly detector flagged, "
                "and a zoomed view of that area on the right.")
    else:
        look = "The image shows the whole part. Our anomaly detector says it is defective."
    return f"""Product: {product.replace('_', ' ')}.
{look}
Measured by the detector (trust these): location {facts.location}, flagged area {facts.area_percent}% of the image.

Which defect type is it? Choose exactly one:
{type_lines}
- other: none of the above

Return JSON with:
- defect_type: one name from the list
- visual_description: max 20 words, what the defect looks like
- confidence: low, medium or high"""


@dataclass
class DefectReport:
    product: str
    location: str
    area_percent: float
    n_regions: int
    bbox: tuple[int, int, int, int]
    defect_type: str | None
    visual_description: str | None
    confidence: str | None
    llm_ok: bool
    llm_seconds: float
    llm_model: str
    view: str

    def to_dict(self) -> dict:
        return asdict(self)


def describe_defect(client: LLMClient, image_path, facts: RegionFacts, product: str,
                    view: str = "boxed_zoom") -> tuple[DefectReport, LLMResult]:
    types = DEFECT_CATALOG.get(product)
    if types is None:
        raise KeyError(f"No defect catalog for {product!r}. Add it to DEFECT_CATALOG.")
    allowed = set(types) | {"other"}

    def validate(d):
        if d.get("defect_type") not in allowed:
            return f"defect_type must be one of {sorted(allowed)}"
        return None

    images = [make_views(image_path, facts)[view]]
    res = client.chat_json(build_prompt(product, types, facts, view), images,
                           schema=defect_schema(list(types)), validate=validate, system=SYSTEM)
    d = res.data or {}
    report = DefectReport(
        product=product, location=facts.location, area_percent=facts.area_percent, n_regions=facts.n_regions,
        bbox=facts.bbox, defect_type=d.get("defect_type"), visual_description=d.get("visual_description"),
        confidence=d.get("confidence"), llm_ok=res.data is not None, llm_seconds=round(res.seconds, 2),
        llm_model=f"{res.provider}:{res.model}", view=view,
    )
    return report, res

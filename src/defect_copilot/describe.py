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

# Version 2, written after the error analysis of notebook 04 (v1 results):
# - "flip" was always answered as "other" -> say clearly it is about the whole part, not a local mark
# - screw thread_top was always called thread_side -> separate them by where the damage sits
# - tile gray_stroke was often called rough -> say what is added (a drawn line) vs damaged (texture)
DEFECT_CATALOG_V2: dict[str, dict[str, str]] = {
    "metal_nut": {
        "bent": "a tab or the outer edge of the nut is bent: the outline is no longer symmetric",
        "color": "a stain or discoloured patch on the metal (different tint), the shape is normal",
        "flip": "the WHOLE nut is upside down: the visible face looks different from a normal nut "
                "(compare with the reference), there may be no local mark at all",
        "scratch": "a thin, bright or dark scratch line on the metal surface, the shape is normal",
    },
    "screw": {
        "manipulated_front": "the tip (front end) of the screw is deformed, cut or missing",
        "scratch_head": "a scratch or dent on the screw head",
        "scratch_neck": "a scratch on the smooth unthreaded part just below the head",
        "thread_side": "the thread outline is damaged: the zig-zag silhouette at the screw's edge is broken or flattened",
        "thread_top": "damage on the thread surface facing the camera, inside the outline; the silhouette looks intact",
    },
    "tile": {
        "crack": "a thin crack line through the tile",
        "glue_strip": "a strip of glue or tape-like residue lying on top of the surface",
        "gray_stroke": "a grey line or smear drawn on top of the surface, like a pencil or marker stroke; "
                       "the texture under it is intact",
        "oil": "a dark, oily stain",
        "rough": "a patch where the surface texture itself is scraped or damaged, nothing added on top",
    },
    "wood": {
        "color": "a spot with a different colour, the surface is not broken",
        "combined": "two or more kinds of damage in the same area (for example a hole and a scratch)",
        "hole": "a small round hole in the wood",
        "liquid": "a liquid stain or drop mark",
        "scratch": "a scratch line across the grain",
    },
}
CATALOGS = {"v1": DEFECT_CATALOG, "v2": DEFECT_CATALOG_V2}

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


def build_prompt(product: str, types: dict[str, str], facts: RegionFacts, view: str, version: str = "v1") -> str:
    type_lines = "\n".join(f"- {name}: {desc}" for name, desc in types.items())
    if view == "ref_boxed_zoom":
        look = ("You get TWO images. Image 1 is a NORMAL, defect-free part for reference. "
                "Image 2 is the part under inspection: on the left with a RED BOX around the area our anomaly "
                "detector flagged, on the right a zoomed view of that area.")
    elif view == "boxed_zoom":
        look = ("The image shows the part on the left with a RED BOX around the area our anomaly detector flagged, "
                "and a zoomed view of that area on the right.")
    else:
        look = "The image shows the whole part. Our anomaly detector says it is defective."
    hint = ""
    if version == "v2":
        hint = ("\nSome defects concern the whole part (for example orientation or overall shape), not only the "
                "boxed area. Look at the whole part as well as the box before answering. "
                "Use 'other' only if none of the types fits.")
    return f"""Product: {product.replace('_', ' ')}.
{look}
Measured by the detector (trust these): location {facts.location}, flagged area {facts.area_percent}% of the image.{hint}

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


def reference_view(path, out_size: int = 448) -> bytes:
    """A normal (defect-free) image of the same product, resized like the other views."""
    import io

    from PIL import Image

    img = Image.open(path).convert("RGB")
    w, h = img.size
    img = img.resize((out_size, int(out_size * h / w)) if w >= h else (int(out_size * w / h), out_size))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def describe_defect(client: LLMClient, image_path, facts: RegionFacts, product: str,
                    view: str = "boxed_zoom", version: str = "v1",
                    reference_image=None) -> tuple[DefectReport, LLMResult]:
    """view: "full" | "boxed_zoom" | "ref_boxed_zoom" (needs reference_image: path of a NORMAL image).
    version: "v1" (first catalog and prompt) or "v2" (after error analysis)."""
    types = CATALOGS[version].get(product)
    if types is None:
        raise KeyError(f"No defect catalog for {product!r}. Add it to DEFECT_CATALOG.")
    allowed = set(types) | {"other"}

    def validate(d):
        if d.get("defect_type") not in allowed:
            return f"defect_type must be one of {sorted(allowed)}"
        return None

    views = make_views(image_path, facts)
    if view == "ref_boxed_zoom":
        if reference_image is None:
            raise ValueError("view 'ref_boxed_zoom' needs reference_image (a normal image of the same product).")
        images = [reference_view(reference_image), views["boxed_zoom"]]
    else:
        images = [views[view]]
    res = client.chat_json(build_prompt(product, types, facts, view, version), images,
                           schema=defect_schema(list(types)), validate=validate, system=SYSTEM)
    d = res.data or {}
    report = DefectReport(
        product=product, location=facts.location, area_percent=facts.area_percent, n_regions=facts.n_regions,
        bbox=facts.bbox, defect_type=d.get("defect_type"), visual_description=d.get("visual_description"),
        confidence=d.get("confidence"), llm_ok=res.data is not None, llm_seconds=round(res.seconds, 2),
        llm_model=f"{res.provider}:{res.model}", view=f"{view}" if version == "v1" else f"{view}@{version}",
    )
    return report, res

"""Turn a heatmap into hard facts and a picture for the LLM.

Design rule: anything we can MEASURE, we compute ourselves (where the defect is, how big it is).
The LLM is only asked for what needs "eyes and words": which kind of defect it looks like,
and a short description. That keeps numbers exact and makes the LLM's job smaller and checkable.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class RegionFacts:
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 in ORIGINAL image pixels
    area_percent: float  # flagged area as % of the image
    location: str  # e.g. "top-left", "center", "bottom-right"
    peak_xy: tuple[int, int]  # hottest point, original pixels
    n_regions: int  # separate hot spots (1 = single defect)

    def to_dict(self) -> dict:
        return asdict(self)


_ROWS = ("top", "middle", "bottom")
_COLS = ("left", "center", "right")


def _location_name(cx: float, cy: float) -> str:
    r, c = min(int(cy * 3), 2), min(int(cx * 3), 2)
    if r == 1 and c == 1:
        return "center"
    if r == 1:
        return f"middle-{_COLS[c]}"
    return f"{_ROWS[r]}-{_COLS[c]}"


def _count_blobs(mask: np.ndarray) -> int:
    """Number of 4-connected regions (small flood fill, no SciPy/OpenCV needed)."""
    seen = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    n = 0
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        n += 1
        stack = [(y, x)]
        seen[y, x] = True
        while stack:
            a, b = stack.pop()
            for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p, q = a + da, b + db
                if 0 <= p < h and 0 <= q < w and mask[p, q] and not seen[p, q]:
                    seen[p, q] = True
                    stack.append((p, q))
    return n


def region_facts(anomaly_map: np.ndarray, original_size: tuple[int, int], rel_level: float = 0.5) -> RegionFacts:
    """anomaly_map: (H, W) heatmap at model resolution. original_size: (width, height) of the photo.

    A pixel belongs to the defect if it is above `rel_level` of the way from the map's median
    (typical normal surface) to its peak. Relative, so it works for every product.
    """
    m = anomaly_map.astype(np.float32)
    base, peak = float(np.median(m)), float(m.max())
    mask = m >= base + rel_level * (peak - base)
    ys, xs = np.nonzero(mask)
    h, w = m.shape
    ow, oh = original_size
    sx, sy = ow / w, oh / h
    py, px = np.unravel_index(int(np.argmax(m)), m.shape)
    bbox = (int(xs.min() * sx), int(ys.min() * sy), int((xs.max() + 1) * sx), int((ys.max() + 1) * sy))
    small = mask[:: max(1, h // 64), :: max(1, w // 64)]  # count blobs on a 64x64 grid (fast)
    return RegionFacts(
        bbox=bbox,
        area_percent=round(float(100.0 * mask.mean()), 2),
        location=_location_name(xs.mean() / w, ys.mean() / h),
        peak_xy=(int(px * sx), int(py * sy)),
        n_regions=_count_blobs(small),
    )


def make_views(image_path, facts: RegionFacts, out_size: int = 448, min_crop: int = 64) -> dict[str, bytes]:
    """Build the PNG images we show the LLM.

    - "full": the whole photo, resized (baseline condition)
    - "boxed_zoom": the photo with a red box around the flagged area, next to a zoomed crop of it
    """
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    x0, y0, x1, y1 = facts.bbox
    # expand the box a little and make it at least min_crop pixels, so the zoom keeps context
    side = max(x1 - x0, y1 - y0, int(min_crop * max(W, H) / 256))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = side * 0.75
    cx0, cy0 = int(max(0, cx - half)), int(max(0, cy - half))
    cx1, cy1 = int(min(W, cx + half)), int(min(H, cy + half))

    full = img.resize((out_size, int(out_size * H / W)) if W >= H else (int(out_size * W / H), out_size))

    boxed = img.copy()
    d = ImageDraw.Draw(boxed)
    d.rectangle([cx0, cy0, cx1, cy1], outline=(255, 0, 0), width=max(2, W // 150))
    boxed = boxed.resize(full.size)
    zoom = img.crop((cx0, cy0, cx1, cy1)).resize((full.size[1], full.size[1]))
    canvas = Image.new("RGB", (boxed.width + zoom.width + 8, boxed.height), (255, 255, 255))
    canvas.paste(boxed, (0, 0))
    canvas.paste(zoom, (boxed.width + 8, 0))

    def png(im):
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    return {"full": png(full), "boxed_zoom": png(canvas)}


def overlay_heatmap(image_path, anomaly_map: np.ndarray, threshold: float | None = None, alpha: float = 0.45):
    """Photo with the anomaly heatmap on top (for the app and reports). Returns a PIL image.
    Colours are scaled from the map's median to max(peak, threshold), so a normal part stays mostly blue."""
    from matplotlib import colormaps

    img = Image.open(image_path).convert("RGB")
    m = anomaly_map.astype(np.float32)
    lo = float(np.median(m))
    hi = max(float(m.max()), float(threshold) if threshold else 0.0, lo + 1e-6)
    norm = np.clip((m - lo) / (hi - lo), 0, 1)
    heat = (colormaps["jet"](norm)[..., :3] * 255).astype(np.uint8)
    heat = Image.fromarray(heat).resize(img.size, Image.BILINEAR)
    return Image.blend(img, heat, alpha)

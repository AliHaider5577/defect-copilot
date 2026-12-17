"""The agent's tools. Each tool is a plain Python function that returns JSON-friendly data.

Rules that keep the agent safe and predictable:
- Pass/fail comes from PatchCore + threshold (inspect_image), never from the LLM.
- Database access for the LLM is read-only.
- onboard_new_line only PROPOSES a model; a human approves it in the registry (no approve tool exists).
"""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from ..describe import CATALOGS, describe_defect
from ..rag import Retriever
from ..registry import ModelRegistry
from ..store import SCHEMA_FOR_LLM, Store
from ..vision import PatchCore, PatchCoreConfig
from ..vision.data import balanced_subset, load_ksdd2, split_normals, take_shots, to_tensors
from ..vision.metrics import calibrate_threshold, classification_report, image_auroc
from ..vision.region import region_facts

# Rule QP-02 as a fixed table: severity is a policy decision, so it's not left to the LLM.
SEVERITY = {
    "high": {"bent", "crack", "thread_side", "thread_top", "manipulated_front", "hole", "combined"},
    "low": {"color", "flip", "glue_strip", "gray_stroke", "liquid"},
}


def severity_of(defect_type: str | None) -> str:
    if defect_type in SEVERITY["high"]:
        return "high"
    if defect_type in SEVERITY["low"]:
        return "low"
    return "medium"


class Toolbox:
    def __init__(self, root: str | Path, client, retriever: Retriever, store: Store, registry: ModelRegistry,
                 image_size: int = 256, device: str | None = None):
        self.root = Path(root)
        self.client, self.retriever, self.store, self.registry = client, retriever, store, registry
        self.image_size, self.device = image_size, device
        self._detectors: dict[str, PatchCore] = {}
        self._last_facts: dict[str, object] = {}  # image -> RegionFacts from inspect_image, reused by describe
        self._last_maps: dict[str, tuple] = {}  # image -> (heatmap, threshold), for the app

    # ---------- helpers ----------
    def detector(self, product: str) -> PatchCore:
        """Active approved model if the registry has one, else the baseline saved by notebook 04.
        All detectors share one CNN in memory (important on an 8 GB laptop)."""
        if product not in self._detectors:
            active = self.registry.active(product)
            path = Path(active["path"]) if active else self.root / "models" / f"mvtec_{product}"
            if not (path / "meta.json").exists():
                raise FileNotFoundError(f"No model for {product!r} at {path}. Run notebook 04 first.")
            m = PatchCore.load(path, device=self.device)
            if self._detectors:
                m.extractor = next(iter(self._detectors.values())).extractor
            self._detectors[product] = m
        return self._detectors[product]

    def reference_image(self, product: str) -> str | None:
        folder = self.root / "data" / "mvtec_ad" / product / "train" / "good"
        files = sorted(folder.glob("*.png"))
        return str(files[0]) if files else None

    # ---------- tools ----------
    def inspect_image(self, image_path: str, product: str) -> dict:
        m = self.detector(product)
        x = to_tensors_from_path(image_path, self.image_size)
        score, amap = m.predict(x)
        facts = region_facts(amap[0], Image.open(image_path).size)
        self._last_facts[image_path] = facts
        self._last_maps[image_path] = (amap[0], float(m.threshold))
        defect = bool(score[0] >= m.threshold)
        return {"image": image_path, "product": product, "score": round(float(score[0]), 3),
                "threshold": round(float(m.threshold), 3), "verdict": "DEFECT" if defect else "PASS",
                "location": facts.location if defect else None, "area_percent": facts.area_percent if defect else None}

    def heatmap(self, image_path: str, product: str):
        """Photo with the heatmap overlaid (PIL image). Not an agent tool: used by the app."""
        from ..vision.region import overlay_heatmap

        if image_path not in self._last_maps:
            self.inspect_image(image_path, product)
        amap, thr = self._last_maps[image_path]
        return overlay_heatmap(image_path, amap, thr)

    def describe(self, image_path: str, product: str) -> dict:
        if image_path not in self._last_facts:
            self.inspect_image(image_path, product)
        report, res = describe_defect(self.client, image_path, self._last_facts[image_path], product,
                                      view="ref_boxed_zoom", version="v2",
                                      reference_image=self.reference_image(product))
        d = report.to_dict()
        d["severity"] = severity_of(d["defect_type"])
        return d

    def search_manuals(self, query: str, product: str | None = None, k: int = 3) -> list[dict]:
        return [{"id": c.id, "product": c.product, "text": c.text}
                for c in self.retriever.search(query, k=k, method="hybrid", product=product)]

    def incident_summary(self, product: str, defect_type: str | None = None, line: str | None = None,
                         days: int = 90) -> dict:
        return self.store.incident_summary(product, defect_type, line, int(days))

    def recent_incidents(self, product: str | None = None, defect_type: str | None = None, line: str | None = None,
                         n: int = 5) -> list[dict]:
        return self.store.recent_incidents(product, defect_type, line, int(n))

    def sql_query(self, sql: str) -> dict:
        return self.store.run_select(sql)

    def onboard_new_line(self, line_name: str, dataset: str = "ksdd2", k_shots: int = 5,
                         base_model: str = "mvtec_tile") -> dict:
        """Few-shot adaptation for a new line. Evaluates on held-out images and registers the model as PENDING."""
        if dataset != "ksdd2":
            return {"error": "Only the 'ksdd2' demo dataset is available for onboarding."}
        t0 = time.time()
        data = self.root / "data" / "ksdd2"
        train, test = load_ksdd2(data, "train"), load_ksdd2(data, "test")
        rest, calib = split_normals(train, 20, seed=1)  # calibration normals, never used as shots
        shots = take_shots(rest, int(k_shots), seed=0)
        eval_set = balanced_subset(test, 50, seed=0)
        base_path = self.root / "models" / base_model
        m = PatchCore.load(base_path, device=self.device) if (base_path / "meta.json").exists() else \
            PatchCore(PatchCoreConfig(image_size=self.image_size), device=self.device)
        sx, _, _ = to_tensors(shots, self.image_size)
        m.add_normal_shots(sx, source_name=f"{line_name}_{k_shots}shots")
        cx, _, _ = to_tensors(calib, self.image_size)
        m.threshold = calibrate_threshold(m.predict(cx)[0])
        ex, ey, _ = to_tensors(eval_set, self.image_size)
        es, _ = m.predict(ex)
        metrics = {"auroc": round(image_auroc(ey, es), 3), "k_shots": int(k_shots),
                   **{k: round(v, 3) if isinstance(v, float) else v
                      for k, v in classification_report(ey, es, m.threshold).items()},
                   "eval_images": len(eval_set), "seconds": round(time.time() - t0, 1)}
        model_id = f"{line_name}_{int(time.time())}"
        path = self.root / "models" / "pending" / model_id
        m.save(path)
        entry = self.registry.propose(model_id, line_name, str(path), metrics,
                                      note=f"base={base_model}, dataset={dataset}")
        return {"model_id": model_id, "status": entry["status"], "metrics": metrics,
                "next_step": "A quality engineer must review and approve this model (QP-05, QP-06)."}


def to_tensors_from_path(path: str, size: int):
    from ..vision.data import load_image

    return load_image(Path(path), size).unsqueeze(0)


# Tool descriptions shown to the chat agent: name -> (description, parameters)
TOOL_SPECS = {
    "inspect_image": ("Run the anomaly detector on one image. Returns score, threshold and verdict PASS/DEFECT.",
                      {"image_path": "path to the image", "product": "metal_nut | screw | tile | wood"}),
    "describe": ("Name the defect type of a flagged image and give its severity (calls the vision LLM).",
                 {"image_path": "path to the image", "product": "metal_nut | screw | tile | wood"}),
    "search_manuals": ("Search the maintenance manuals and quality procedures. Returns sections with IDs to cite.",
                       {"query": "what to look for", "product": "optional: metal_nut | screw | tile | wood"}),
    "incident_summary": ("Counts, downtime and top root causes from the incident history.",
                         {"product": "metal_nut | screw | tile | wood", "defect_type": "optional",
                          "line": "optional, e.g. MN-2", "days": "optional, default 90"}),
    "recent_incidents": ("The latest incidents, newest first.",
                         {"product": "optional", "defect_type": "optional", "line": "optional", "n": "optional"}),
    "sql_query": ("Read-only SQL (one SELECT) for questions the other tools can't answer. " + SCHEMA_FOR_LLM,
                  {"sql": "a single SELECT statement"}),
    "onboard_new_line": ("Set up inspection for a NEW production line from a few normal images. Only proposes a "
                         "model; a human must approve it.",
                         {"line_name": "name for the new line", "dataset": "'ksdd2' (demo dataset)",
                          "k_shots": "number of normal images, e.g. 5"}),
}
DEFECT_TYPES = {p: sorted(t) for p, t in CATALOGS["v2"].items()}

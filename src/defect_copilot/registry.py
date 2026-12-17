"""Model registry with human approval (quality procedure QP-06).

The agent may PROPOSE a new or adapted model. It is stored with status "pending" and is never used for
inspection until a person approves it. `approve()` is deliberately NOT exposed as an agent tool:
only a human calls it, and every decision is recorded with who made it and when.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


class ModelRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.models: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.models, indent=2))

    def propose(self, model_id: str, product: str, model_path: str, metrics: dict, proposed_by: str = "agent",
                note: str = "") -> dict:
        if model_id in self.models:
            raise ValueError(f"Model {model_id} already exists")
        entry = {"model_id": model_id, "product": product, "path": model_path, "metrics": metrics,
                 "status": "pending", "proposed_by": proposed_by, "proposed_at": _now(), "note": note,
                 "decided_by": None, "decided_at": None}
        self.models[model_id] = entry
        self._save()
        return entry

    def approve(self, model_id: str, approver: str) -> dict:
        """Human-only: make a pending model the active one for its product."""
        return self._decide(model_id, approver, "approved")

    def reject(self, model_id: str, approver: str, reason: str = "") -> dict:
        e = self._decide(model_id, approver, "rejected")
        e["note"] = (e["note"] + " | rejected: " + reason).strip(" |")
        self._save()
        return e

    def _decide(self, model_id: str, approver: str, status: str) -> dict:
        if not approver or approver.lower() in {"agent", "assistant", "llm", "system"}:
            raise PermissionError("Model decisions must be made by a named person, not by the assistant.")
        e = self.models[model_id]
        if e["status"] != "pending":
            raise ValueError(f"{model_id} is already {e['status']}")
        if status == "approved":  # only one active model per product
            for other in self.models.values():
                if other["product"] == e["product"] and other["status"] == "approved":
                    other["status"] = "retired"
        e.update(status=status, decided_by=approver, decided_at=_now())
        self._save()
        return e

    def active(self, product: str) -> dict | None:
        return next((m for m in self.models.values() if m["product"] == product and m["status"] == "approved"), None)

    def pending(self) -> list[dict]:
        return [m for m in self.models.values() if m["status"] == "pending"]


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

"""Agent layer tests in a tiny fake factory: random-weight PatchCore, generated images, scripted LLM."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from defect_copilot.agent import TOOL_SPECS, ChatAgent, Toolbox, inspect_and_report, severity_of, to_markdown
from defect_copilot.llm.client import LLMClient
from defect_copilot.rag import Retriever, load_chunks
from defect_copilot.registry import ModelRegistry
from defect_copilot.store import Store
from defect_copilot.vision import PatchCore, PatchCoreConfig

KB = Path(__file__).resolve().parents[1] / "knowledge"
CFG = PatchCoreConfig(backbone="resnet18", image_size=64, pretrained=False, coreset_ratio=0.5, blur_sigma=1.0)


class ScriptedLLM(LLMClient):
    provider = "fake"

    def __init__(self, chat_replies=None, defect="crack"):
        super().__init__("m", max_retries=1)
        self.chat_replies = list(chat_replies or [])
        self.defect, self.calls = defect, []

    def _call(self, prompt, images, schema, system):
        self.calls.append(prompt[:40])
        if prompt.startswith("Tools:"):
            return json.dumps(self.chat_replies.pop(0)), 50, 10
        if "Which defect type" in prompt:
            return json.dumps({"defect_type": self.defect, "visual_description": "thin line", "confidence": "high"}), 9, 9
        if prompt.startswith("Manual sections:"):
            return json.dumps({"answerable": True, "answer": "Reduce zone 3 fan speed.", "citations": ["TL-01"]}), 9, 9
        raise AssertionError("unexpected prompt")


def _img(path, seed, defect=False):
    a = (np.random.default_rng(seed).random((64, 64, 3)) * 40).astype(np.uint8)
    if defect:
        a[20:24, 10:50] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)
    return str(path)


@pytest.fixture
def factory(tmp_path):
    import torch

    from defect_copilot.vision.data import load_image, to_tensors  # noqa: F401

    good = [_img(tmp_path / "data/mvtec_ad/tile/train/good" / f"{i:03d}.png", i) for i in range(6)]
    m = PatchCore(CFG, device="cpu").fit(torch.stack([load_image(Path(p), 64) for p in good]))
    m.threshold = 1e9  # nothing fails yet
    m.save(tmp_path / "models/mvtec_tile")
    fake_embed = lambda texts, kind: [[float(len(t) % 7), 1.0, float(t.count("crack"))] for t in texts]  # noqa: E731
    retr = Retriever(load_chunks(KB / "manuals"), embed=fake_embed, embed_model="fake")
    store = Store(tmp_path / "db.sqlite", KB / "incidents.csv")
    return tmp_path, retr, store, ModelRegistry(tmp_path / "models/registry.json")


def _toolbox(factory, llm):
    root, retr, store, reg = factory
    return Toolbox(root, llm, retr, store, reg, image_size=64, device="cpu")


def test_pass_path_uses_no_llm(factory):
    llm = ScriptedLLM()
    tb = _toolbox(factory, llm)
    r = inspect_and_report(tb, _img(factory[0] / "q.png", 99), "tile", "TL-1")
    assert r["inspection"]["verdict"] == "PASS" and r["llm_calls"] == 0 and llm.calls == []
    assert "Verdict: PASS" in to_markdown(r)


def test_defect_path_report_and_recurring_alert(factory):
    llm = ScriptedLLM(defect="crack")
    tb = _toolbox(factory, llm)
    tb.detector("tile").threshold = 0.0  # everything is a defect
    img = _img(factory[0] / "d.png", 5, defect=True)
    for t in ("2026-12-15 08:00:00", "2026-12-15 09:00:00", "2026-12-15 10:00:00"):
        r = inspect_and_report(tb, img, "tile", "TL-1", now=t)
    assert r["description"]["defect_type"] == "crack" and r["description"]["severity"] == "high"
    assert r["advice"]["citations"] == ["TL-01"] and r["llm_calls"] == 2
    assert r["history"]["product"] == "tile" and r["recurring"]["stop_line"] is True
    md = to_markdown(r)
    assert "ALERT" in md and "TL-01" in md and "QP-01" in md


def test_chat_agent_tools_errors_and_final(factory):
    replies = [
        {"thought": "", "action": "tool", "tool": "approve_model", "args": {}},  # no such tool
        {"thought": "", "action": "tool", "tool": "incident_summary", "args": {"product": "metal_nut", "x": 1}},
        {"thought": "", "action": "tool", "tool": "incident_summary",
         "args": {"product": "metal_nut", "defect_type": "flip", "line": "MN-2", "days": 60}},
        {"thought": "", "action": "final", "answer": "9 flips, mostly a worn wiper (MN-03).", "sources": ["MN-03"]},
    ]
    agent = ChatAgent(ScriptedLLM(replies), _toolbox(factory, None))
    out = agent.ask("Flips on MN-2?")
    assert out["ok"] and out["tools_used"] == ["approve_model", "incident_summary", "incident_summary"]
    assert "Unknown tool" in out["steps"][0]["observation"] and "Unknown argument" in out["steps"][1]["observation"]
    assert "orientation wiper worn" in out["steps"][2]["observation"] and out["llm_calls"] == 4


def test_chat_agent_stops_after_max_steps(factory):
    loop = [{"thought": "", "action": "tool", "tool": "recent_incidents", "args": {"n": 1}}] * 10
    out = ChatAgent(ScriptedLLM(loop), _toolbox(factory, None), max_steps=3).ask("loop")
    assert not out["ok"] and len(out["tools_used"]) == 3


def test_no_tool_can_approve_or_write():
    assert not any(w in name for name in TOOL_SPECS for w in ("approve", "delete", "update", "insert", "activate"))
    assert severity_of("flip") == "low" and severity_of("crack") == "high" and severity_of("scratch") == "medium"


def test_onboarding_only_proposes(factory):
    root = factory[0]
    for split, n in (("train", 30), ("test", 12)):
        for i in range(n):
            d = split == "test" and i % 2 == 1
            _img(root / "data/ksdd2" / split / f"{i}.png", 500 + i, defect=d)
            mask = np.zeros((64, 64), np.uint8)
            if d:
                mask[20:24, 10:50] = 255
            Image.fromarray(mask).save(root / "data/ksdd2" / split / f"{i}_GT.png")
    tb = _toolbox(factory, None)
    out = tb.onboard_new_line("steel_strip", "ksdd2", k_shots=3, base_model="mvtec_tile")
    assert out["status"] == "pending" and 0 <= out["metrics"]["auroc"] <= 1
    assert tb.registry.active("steel_strip") is None
    assert (Path(tb.registry.pending()[0]["path"]) / "meta.json").exists()

"""run_conditions: caches successes, retries failures on the next run, and summarize() counts correctly."""
import json

import numpy as np
from PIL import Image

from defect_copilot.eval_descriptions import Condition, run_conditions, summarize
from defect_copilot.llm.client import LLMClient
from defect_copilot.vision.region import region_facts


class ScriptedLLM(LLMClient):
    provider = "fake"

    def __init__(self, answers):
        super().__init__("m", max_retries=0)
        self.answers = list(answers)
        self.n = 0

    def _call(self, prompt, images, schema, system):
        self.n += 1
        a = self.answers.pop(0)
        if a == "FAIL":
            raise RuntimeError("HTTP 429")
        return json.dumps({"defect_type": a, "visual_description": "x", "confidence": "low"}), 1000, 20


def _item(tmp_path, name, true_type):
    p = tmp_path / f"{name}.png"
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(p)
    m = np.zeros((32, 32), np.float32)
    m[10:14, 10:14] = 3
    return {"product": "tile", "true_type": true_type, "image": str(p), "facts": region_facts(m, (64, 64)),
            "score": 1.0, "pointing_hit": True}


def test_cache_and_retry(tmp_path):
    items = [_item(tmp_path, "a", "crack"), _item(tmp_path, "b", "oil")]
    conds = [Condition("A", "boxed_zoom", "v1"), Condition("B", "boxed_zoom", "v2")]
    cache = tmp_path / "cache.jsonl"

    llm = ScriptedLLM(["crack", "crack", "FAIL", "oil"])
    df = run_conditions(llm, items, conds, cache)
    assert llm.n == 4 and len(df) == 4 and int((~df.llm_ok).sum()) == 1
    s = summarize(df).set_index("condition")
    assert s.loc["A", "accuracy"] == 0.5 and s.loc["B", "accuracy"] == 1.0  # A: one call failed
    assert s.loc["A", "failed_calls"] == 1 and s.loc["A", "tokens_per_call"] > 0

    llm2 = ScriptedLLM(["oil"])  # second run: only the failed call is repeated
    df2 = run_conditions(llm2, items, conds, cache)
    assert llm2.n == 1 and df2.correct.all()
    assert len(cache.read_text().splitlines()) == 4

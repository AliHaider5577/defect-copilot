"""Tests for region facts and the description step, using a fake LLM (no Ollama needed)."""
import json

import numpy as np
from PIL import Image

from defect_copilot.describe import describe_defect
from defect_copilot.llm.client import LLMClient, _parse_json
from defect_copilot.vision.region import make_views, region_facts


class FakeLLM(LLMClient):
    provider = "fake"

    def __init__(self, answers):
        super().__init__("fake-model")
        self.answers = list(answers)
        self.calls = []

    def _call(self, prompt, images, schema, system):
        self.calls.append((prompt, len(images), schema))
        return self.answers.pop(0), 10, 5


def _map_with_spot(y, x):
    m = np.zeros((64, 64), np.float32)
    m[y - 3 : y + 3, x - 3 : x + 3] = 5.0
    return m


def test_region_facts_location_and_bbox():
    f = region_facts(_map_with_spot(8, 55), original_size=(640, 640))
    assert f.location == "top-right"
    assert f.n_regions == 1
    x0, y0, x1, y1 = f.bbox
    assert 500 < x0 < x1 <= 640 and 0 <= y0 < y1 < 200
    assert 0 < f.area_percent < 5


def test_two_spots_counted():
    m = _map_with_spot(10, 10) + _map_with_spot(50, 50)
    assert region_facts(m, (64, 64)).n_regions == 2


def test_parse_json_variants():
    assert _parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _parse_json('Sure! {"a": 2} hope this helps') == {"a": 2}
    assert _parse_json("no json here") is None


def test_describe_retries_invalid_type_then_succeeds(tmp_path):
    img = tmp_path / "x.png"
    Image.fromarray((np.random.default_rng(0).random((128, 128, 3)) * 255).astype(np.uint8)).save(img)
    facts = region_facts(_map_with_spot(30, 30), (128, 128))
    views = make_views(img, facts)
    assert views["full"][:4] == b"\x89PNG" and views["boxed_zoom"][:4] == b"\x89PNG"

    bad = json.dumps({"defect_type": "rust", "visual_description": "x", "confidence": "high"})
    good = json.dumps({"defect_type": "scratch", "visual_description": "thin line", "confidence": "medium"})
    llm = FakeLLM([bad, good])
    report, res = describe_defect(llm, img, facts, "metal_nut")
    assert report.defect_type == "scratch" and report.llm_ok and res.attempts == 2
    assert "red box" in llm.calls[0][0].lower() and llm.calls[0][1] == 1
    assert "other" in llm.calls[0][2]["properties"]["defect_type"]["enum"]


def test_describe_gives_up_cleanly(tmp_path):
    img = tmp_path / "x.png"
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(img)
    facts = region_facts(_map_with_spot(30, 30), (64, 64))
    report, res = describe_defect(FakeLLM(["nope", "still nope"]), img, facts, "tile", view="full")
    assert not report.llm_ok and report.defect_type is None and res.error


def test_v2_reference_view_sends_two_images(tmp_path):
    img, ref = tmp_path / "x.png", tmp_path / "ref.png"
    for p in (img, ref):
        Image.fromarray((np.random.default_rng(1).random((96, 96, 3)) * 255).astype(np.uint8)).save(p)
    facts = region_facts(_map_with_spot(30, 30), (96, 96))
    good = json.dumps({"defect_type": "flip", "visual_description": "upside down", "confidence": "high"})
    llm = FakeLLM([good])
    report, _ = describe_defect(llm, img, facts, "metal_nut", view="ref_boxed_zoom", version="v2", reference_image=ref)
    prompt, n_images, _ = llm.calls[0]
    assert n_images == 2 and "Image 1 is a NORMAL" in prompt and "whole part" in prompt
    assert "WHOLE nut is upside down" in prompt  # v2 definition used
    assert report.defect_type == "flip" and report.view == "ref_boxed_zoom@v2"


def test_ref_view_requires_reference(tmp_path):
    import pytest

    img = tmp_path / "x.png"
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(img)
    facts = region_facts(_map_with_spot(30, 30), (64, 64))
    with pytest.raises(ValueError):
        describe_defect(FakeLLM([]), img, facts, "tile", view="ref_boxed_zoom")

"""Store (SQL safety, summaries, recurring rule) and registry (human approval) tests."""
from pathlib import Path

import pytest

from defect_copilot.registry import ModelRegistry
from defect_copilot.store import Store

CSV = Path(__file__).resolve().parents[1] / "knowledge" / "incidents.csv"


def test_summary_finds_planted_pattern(tmp_path):
    s = Store(tmp_path / "db.sqlite", CSV)
    summ = s.incident_summary("metal_nut", "flip", line="MN-2", days=60)
    assert summ["incidents"] >= 9 and summ["top_root_causes"][0]["root_cause"] == "orientation wiper worn"
    assert summ["top_root_causes"][0]["manual_section"] == "MN-03"
    assert len(s.recent_incidents("screw", n=3)) == 3


def test_sql_is_read_only(tmp_path):
    s = Store(tmp_path / "db.sqlite", CSV)
    ok = s.run_select("SELECT line, COUNT(*) FROM incidents GROUP BY line")
    assert ok["columns"] == ["line", "COUNT(*)"] and len(ok["rows"]) == 6
    assert "error" in s.run_select("DELETE FROM incidents")
    assert "error" in s.run_select("SELECT 1; DROP TABLE incidents")
    assert "error" in s.run_select("WITH x AS (SELECT 1) DELETE FROM incidents")  # passes the prefix check...
    assert s.run_select("SELECT COUNT(*) FROM incidents")["rows"][0][0] == 168  # ...but the RO connection refused it


def test_recurring_rule(tmp_path):
    s = Store(tmp_path / "db.sqlite", CSV)
    for t in ("2026-12-15 08:00:00", "2026-12-15 10:00:00", "2026-12-15 13:00:00"):
        s.log_inspection("MN-2", "metal_nut", "x.png", 5.0, 4.5, "DEFECT", "flip", "low", time=t)
    assert s.recent_flags("MN-2", "flip", hours=8, now="2026-12-15 14:00:00") == 3
    assert s.recent_flags("MN-2", "flip", hours=2, now="2026-12-15 14:00:00") == 1


def test_registry_needs_a_person(tmp_path):
    r = ModelRegistry(tmp_path / "reg.json")
    r.propose("ksdd2_v1", "ksdd2", "models/x", {"auroc": 0.95})
    assert r.active("ksdd2") is None and len(r.pending()) == 1
    with pytest.raises(PermissionError):
        r.approve("ksdd2_v1", "agent")
    r.approve("ksdd2_v1", "Ali Haider")
    assert r.active("ksdd2")["decided_by"] == "Ali Haider"
    assert ModelRegistry(tmp_path / "reg.json").active("ksdd2")["model_id"] == "ksdd2_v1"  # persisted

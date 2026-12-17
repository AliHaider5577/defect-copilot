"""App handlers without a browser: inspection, chat formatting, onboarding and human approval."""
from test_agent import ScriptedLLM, _img, _toolbox, factory  # noqa: F401  (pytest fixture import)

from defect_copilot.agent import ChatAgent
from defect_copilot.app import agent_reply, decide, models_table, products, run_inspection


def test_inspection_returns_report_and_heatmap(factory):  # noqa: F811
    tb = _toolbox(factory, ScriptedLLM(defect="crack"))
    md, heat, report = run_inspection(tb, _img(factory[0] / "q.png", 3), "tile", "TL-1")
    assert "Verdict: PASS" in md and "PatchCore decides" in md
    assert heat.size == (64, 64) and report["inspection"]["verdict"] == "PASS"
    assert run_inspection(tb, None, "tile", "TL-1")[0] == "Upload a photo first."


def test_chat_shows_tools_and_sources(factory):  # noqa: F811
    replies = [{"thought": "", "action": "tool", "tool": "recent_incidents", "args": {"product": "wood", "n": 2}},
               {"thought": "", "action": "final", "answer": "Two recent wood incidents.", "sources": ["INC-0167"]}]
    agent = ChatAgent(ScriptedLLM(replies), _toolbox(factory, None))
    hist = agent_reply(agent, "latest wood incidents?", [])
    assert hist[0] == {"role": "user", "content": "latest wood incidents?"}
    assert "Tools: recent_incidents" in hist[1]["content"] and "INC-0167" in hist[1]["content"]
    assert agent_reply(agent, "   ", hist) == hist


def test_approval_needs_a_named_person(factory):  # noqa: F811
    tb = _toolbox(factory, None)
    tb.registry.propose("steel_1", "steel_strip", "models/x", {"auroc": 0.92, "k_shots": 5})
    assert models_table(tb)[0][2] == "pending" and "steel_strip" not in products(tb)
    msg, _ = decide(tb, "steel_1", "agent", "approve")
    assert msg.startswith("Not done")
    msg, table = decide(tb, "steel_1", "Ali Haider", "approve")
    assert "approved by Ali Haider" in msg and table[0][2] == "approved" and "steel_strip" in products(tb)
    assert decide(tb, "nope", "Ali", "approve")[0].startswith("Unknown model id")

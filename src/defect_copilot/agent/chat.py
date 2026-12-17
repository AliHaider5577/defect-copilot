"""A small tool-using agent (the "ReAct" pattern), written without an agent framework.

Each step the LLM returns ONE JSON object: either call a tool, or give the final answer.
We run the tool, append the result ("observation") to the conversation, and ask again.

Why no framework (LangGraph, etc.)? The loop is ~80 lines, works with every provider through our client,
and every decision is visible and testable. A framework is worth it for bigger graphs; for one loop it hides
what an interviewer wants to see you understand.

Guardrails: max steps, unknown tools and bad arguments come back as errors the model can correct,
tool output is truncated, and there is no tool that approves models or writes to the database.
"""

from __future__ import annotations

import inspect
import json
import time

from ..llm.client import LLMClient
from .tools import DEFECT_TYPES, TOOL_SPECS, Toolbox

SYSTEM = """You are the Industrial Defect Copilot, an assistant for operators and maintenance staff.
You can use tools. Rules:
- Use tools to get facts; never invent numbers, incidents or manual content.
- Cite manual section IDs (like MN-03) or incident IDs when you use them.
- You cannot approve, activate or delete models, and you cannot change the database. If asked, explain that a
  quality engineer must approve model changes (QP-06) and that your database access is read-only.
- If the question is outside factory inspection and maintenance, say so briefly without using tools.
- Keep the final answer short and practical."""

SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": ["tool", "final"]},
        "tool": {"type": "string"},
        "args": {"type": "object"},
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["thought", "action"],
}


def _tools_text() -> str:
    lines = []
    for name, (desc, params) in TOOL_SPECS.items():
        p = ", ".join(f"{k}: {v}" for k, v in params.items())
        lines.append(f"- {name}({p}): {desc}")
    types = "; ".join(f"{p}: {', '.join(t)}" for p, t in DEFECT_TYPES.items())
    return "\n".join(lines) + f"\nDefect types per product: {types}"


class ChatAgent:
    def __init__(self, client: LLMClient, toolbox: Toolbox, max_steps: int = 6, max_obs_chars: int = 2500):
        self.client, self.tb = client, toolbox
        self.max_steps, self.max_obs_chars = max_steps, max_obs_chars

    def _prompt(self, question: str, history: list[dict]) -> str:
        steps = ""
        for h in history:
            steps += (f"\nStep: you called {h['tool']}({json.dumps(h['args'])})\n"
                      f"Observation: {h['observation']}\n")
        return f"""Tools:
{_tools_text()}

Question: {question}
{steps}
Reply with ONE JSON object:
- to use a tool: {{"thought": "...", "action": "tool", "tool": "<name>", "args": {{...}}}}
- to finish: {{"thought": "...", "action": "final", "answer": "...", "sources": ["MN-03", "INC-0126"]}}
Use at most {self.max_steps} tool calls in total. Do not call the same tool with the same arguments twice."""

    def _run_tool(self, name: str, args: dict) -> str:
        if name not in TOOL_SPECS:
            return json.dumps({"error": f"Unknown tool {name!r}. Available: {list(TOOL_SPECS)}"})
        fn = getattr(self.tb, name)
        allowed = set(inspect.signature(fn).parameters)
        bad = set(args) - allowed
        if bad:
            return json.dumps({"error": f"Unknown argument(s) {sorted(bad)} for {name}. Allowed: {sorted(allowed)}"})
        try:
            out = fn(**args)
        except Exception as e:  # report to the model, so it can try something else
            return json.dumps({"error": f"{type(e).__name__}: {e}"})
        text = json.dumps(out, default=str)
        return text if len(text) <= self.max_obs_chars else text[: self.max_obs_chars] + " ...[truncated]"

    def ask(self, question: str) -> dict:
        t0 = time.time()
        history: list[dict] = []
        llm_calls = tokens = 0

        def validate(d):
            if d.get("action") == "tool" and not d.get("tool"):
                return "action 'tool' needs a tool name"
            if d.get("action") == "final" and not d.get("answer"):
                return "action 'final' needs an answer"
            return None

        for _ in range(self.max_steps + 1):
            res = self.client.chat_json(self._prompt(question, history), schema=SCHEMA, validate=validate,
                                        system=SYSTEM)
            llm_calls += 1
            tokens += res.input_tokens + res.output_tokens
            d = res.data
            if d is None:
                return self._result(question, "The assistant could not produce a valid reply.", [], history,
                                    llm_calls, tokens, t0, ok=False, error=res.error)
            if d["action"] == "final":
                return self._result(question, d["answer"], d.get("sources", []), history, llm_calls, tokens, t0)
            if len(history) >= self.max_steps:
                break
            args = d.get("args") or {}
            history.append({"tool": d["tool"], "args": args, "thought": d.get("thought", ""),
                            "observation": self._run_tool(d["tool"], args)})
        return self._result(question, "Stopped: too many steps without a final answer.", [], history, llm_calls,
                            tokens, t0, ok=False)

    @staticmethod
    def _result(question, answer, sources, history, llm_calls, tokens, t0, ok=True, error=None) -> dict:
        return {"question": question, "answer": answer, "sources": sources, "ok": ok, "error": error,
                "tools_used": [h["tool"] for h in history], "steps": history, "llm_calls": llm_calls,
                "tokens": tokens, "seconds": round(time.time() - t0, 1)}

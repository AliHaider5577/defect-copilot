"""Checks the exact request we send to Ollama, using a tiny fake server on localhost."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from defect_copilot.llm.client import OllamaClient, ollama_running

RECEIVED = []


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "qwen2.5vl:3b"}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        RECEIVED.append((self.path, payload))
        if self.path == "/api/embed":
            self._send({"embeddings": [[0.1, 0.2]] * len(payload["input"])})
        else:
            self._send({"message": {"content": '{"ok": true}'}, "prompt_eval_count": 12, "eval_count": 3})


def test_ollama_payload_and_parsing():
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = f"http://127.0.0.1:{server.server_port}"
    try:
        assert ollama_running(host)
        c = OllamaClient(host=host)
        assert c.available_models() == ["qwen2.5vl:3b"]
        res = c.chat_json("hi", images=[b"\x89PNGfake"], schema={"type": "object"}, system="sys")
        assert res.data == {"ok": True} and res.input_tokens == 12 and res.output_tokens == 3
        path, p = RECEIVED[-1]
        assert path == "/api/chat" and p["stream"] is False and p["format"] == {"type": "object"}
        assert p["messages"][0]["role"] == "system" and len(p["messages"][1]["images"]) == 1
        assert p["options"]["temperature"] == 0.0
        assert c.embed(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    finally:
        server.shutdown()


class FakeOpenAICompat(BaseHTTPRequestHandler):
    calls = []
    reject_schema = False
    rate_limit_once = False

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"data": [{"id": "models/gemini-flash-latest"}, {"id": "models/other"}]})

    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        cls.calls.append((self.headers["Authorization"], p))
        if cls.rate_limit_once:
            cls.rate_limit_once = False
            return self._send(429, {"error": "slow down"})
        if cls.reject_schema and p.get("response_format", {}).get("type") == "json_schema":
            return self._send(400, {"error": "json_schema not supported"})
        self._send(200, {"choices": [{"message": {"content": '{"ok": 1}'}}],
                         "usage": {"prompt_tokens": 7, "completion_tokens": 2}})


def _serve(handler):
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_openai_compatible_schema_fallback_and_rate_limit(monkeypatch):
    import defect_copilot.llm.client as c

    monkeypatch.setattr(c.time, "sleep", lambda s: None)  # don't actually wait in tests
    FakeOpenAICompat.calls, FakeOpenAICompat.reject_schema, FakeOpenAICompat.rate_limit_once = [], True, True
    server, url = _serve(FakeOpenAICompat)
    try:
        cl = c.OpenAICompatibleClient("gemini-flash-latest", url, "KEY", extra={"reasoning_effort": "low"})
        assert cl.list_models() == ["gemini-flash-latest", "other"]
        res = cl.chat_json("hi", images=[b"png"], schema={"type": "object"})
        assert res.data == {"ok": 1} and res.input_tokens == 7
        auths = [a for a, _ in FakeOpenAICompat.calls]
        assert set(auths) == {"Bearer KEY"}
        first, last = FakeOpenAICompat.calls[0][1], FakeOpenAICompat.calls[-1][1]
        assert first["response_format"]["type"] == "json_schema" and first["reasoning_effort"] == "low"
        assert last["response_format"]["type"] == "json_object" and "reasoning_effort" not in last
        assert "Reply with ONLY a JSON object" in last["messages"][-1]["content"][-1]["text"]
        assert last["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    finally:
        server.shutdown()


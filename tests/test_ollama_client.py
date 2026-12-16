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

"""Checks the Gemini request format, the 429 back-off and .env loading, with a fake local server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from defect_copilot.llm.client import GeminiClient, get_client, load_env_file

SEEN = []
STATE = {"fail_once": True}


class FakeGemini(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, self.headers["x-goog-api-key"], payload))
        if self.path.endswith(":generateContent") and STATE["fail_once"]:
            STATE["fail_once"] = False
            return self._send(429, {"error": "rate limited"})
        if self.path.endswith(":batchEmbedContents"):
            return self._send(200, {"embeddings": [{"values": [1.0, 0.0]} for _ in payload["requests"]]})
        self._send(200, {"candidates": [{"content": {"parts": [{"text": '{"defect_type": "scratch"}'}]}}],
                         "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 9}})


def test_gemini_request_backoff_and_embed(monkeypatch):
    monkeypatch.setenv("GEMINI_BACKOFF", "0")
    server = HTTPServer(("127.0.0.1", 0), FakeGemini)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        c = GeminiClient(model="gemini-test", api_key="k123", base_url=f"http://127.0.0.1:{server.server_port}",
                         min_interval=0)
        res = c.chat_json("what defect?", images=[b"\x89PNG"], schema={"type": "object"}, system="be brief")
        assert res.data == {"defect_type": "scratch"} and res.input_tokens == 300 and res.output_tokens == 9
        path, key, p = SEEN[-1]
        assert path == "/models/gemini-test:generateContent" and key == "k123"
        assert p["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "image/png"
        assert p["generationConfig"]["responseMimeType"] == "application/json"
        assert p["systemInstruction"]["parts"][0]["text"] == "be brief"
        assert len([s for s in SEEN if s[0].endswith(":generateContent")]) == 2  # 429 then success
        assert c.embed(["a", "b", "c"], model="emb") == [[1.0, 0.0]] * 3
    finally:
        server.shutdown()


def test_env_file_selects_provider(tmp_path, monkeypatch):
    monkeypatch.delenv("DEFECT_COPILOT_LLM", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("# my settings\nDEFECT_COPILOT_LLM=gemini\nGEMINI_API_KEY='abc'\n")
    sub = tmp_path / "notebooks"
    sub.mkdir()
    monkeypatch.chdir(sub)
    assert load_env_file() == tmp_path / ".env"
    c = get_client()
    assert c.provider == "gemini" and c.api_key == "abc"

"""One small interface for every LLM provider.

The rest of the project calls `client.chat_json(prompt, images, schema)` and never cares
whether the model runs locally (Ollama, free) or in the cloud (Claude / OpenAI, paid).
Switch with the environment variable DEFECT_COPILOT_LLM = ollama | anthropic | openai.

Every call returns the parsed JSON plus usage numbers (latency, tokens), because an AI engineer
must be able to say what each answer cost and how long it took.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LLMResult:
    data: dict | None  # parsed JSON, or None if the model never produced valid JSON
    raw: str
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1
    error: str | None = None
    provider: str = ""
    model: str = ""
    extra: dict = field(default_factory=dict)


def _b64(image: bytes | str | Path) -> str:
    if isinstance(image, (str, Path)):
        image = Path(image).read_bytes()
    return base64.b64encode(image).decode()


def _parse_json(text: str) -> dict | None:
    """Accept plain JSON or JSON inside a ```json block. Return None if impossible."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text[4:] if text.startswith("json") else text
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


class LLMClient:
    provider = "base"

    def __init__(self, model: str, temperature: float = 0.0, max_retries: int = 1):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def _call(self, prompt: str, images: list, schema: dict | None, system: str | None) -> tuple[str, int, int]:
        raise NotImplementedError

    def chat_json(self, prompt: str, images: list | None = None, schema: dict | None = None,
                  validate=None, system: str | None = None) -> LLMResult:
        """Ask for JSON. Retry once if the output is not valid JSON or fails `validate(data)`."""
        images = images or []
        t0 = time.time()
        tin = tout = 0
        raw, err = "", None
        for attempt in range(1, self.max_retries + 2):
            try:
                raw, i, o = self._call(prompt, images, schema, system)
                tin, tout = tin + i, tout + o
            except Exception as e:  # network or server error: record it, don't crash a long evaluation
                err = f"{type(e).__name__}: {e}"
                continue
            data = _parse_json(raw)
            if data is not None:
                problem = validate(data) if validate else None
                if not problem:
                    return LLMResult(data, raw, time.time() - t0, tin, tout, attempt, None, self.provider, self.model)
                err = f"invalid: {problem}"
            else:
                err = "no JSON in output"
            prompt = prompt + "\n\nYour previous answer was not valid. Reply with ONLY the JSON object."
        return LLMResult(None, raw, time.time() - t0, tin, tout, self.max_retries + 1, err, self.provider, self.model)


class OllamaClient(LLMClient):
    """Local models, free. Needs the Ollama app running (http://localhost:11434)."""

    provider = "ollama"

    def __init__(self, model: str = "qwen2.5vl:3b", host: str | None = None, timeout: int = 300, **kw):
        super().__init__(model, **kw)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.host + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _call(self, prompt, images, schema, system):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        msg = {"role": "user", "content": prompt}
        if images:
            msg["images"] = [_b64(im) for im in images]
        messages.append(msg)
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": self.temperature}}
        if schema:
            payload["format"] = schema  # Ollama constrains decoding to this JSON schema
        out = self._post("/api/chat", payload)
        return out["message"]["content"], out.get("prompt_eval_count", 0), out.get("eval_count", 0)

    def available_models(self) -> list[str]:
        req = urllib.request.Request(self.host + "/api/tags")
        with urllib.request.urlopen(req, timeout=10) as r:
            return [m["name"] for m in json.loads(r.read())["models"]]

    def embed(self, texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
        return self._post("/api/embed", {"model": model, "input": texts})["embeddings"]


class AnthropicClient(LLMClient):
    """Claude (paid). pip install anthropic, and set ANTHROPIC_API_KEY."""

    provider = "anthropic"

    def __init__(self, model: str | None = None, **kw):
        super().__init__(model or os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5"), **kw)
        import anthropic  # imported here so the free path needs no extra packages

        self.sdk = anthropic.Anthropic()

    def _call(self, prompt, images, schema, system):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(im)}}
                   for im in images]
        if schema:
            prompt += "\n\nReply with ONLY a JSON object matching this schema:\n" + json.dumps(schema)
        content.append({"type": "text", "text": prompt})
        kwargs = {"system": system} if system else {}
        r = self.sdk.messages.create(model=self.model, max_tokens=800, temperature=self.temperature,
                                     messages=[{"role": "user", "content": content}], **kwargs)
        return r.content[0].text, r.usage.input_tokens, r.usage.output_tokens


class OpenAIClient(LLMClient):
    """OpenAI (paid). pip install openai, set OPENAI_API_KEY and OPENAI_MODEL (a vision-capable model)."""

    provider = "openai"

    def __init__(self, model: str | None = None, **kw):
        model = model or os.environ.get("OPENAI_MODEL")
        if not model:
            raise ValueError("Set OPENAI_MODEL to a vision-capable model name.")
        super().__init__(model, **kw)
        import openai

        self.sdk = openai.OpenAI()

    def _call(self, prompt, images, schema, system):
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64(im)}} for im in images]
        if schema:
            prompt += "\n\nReply with ONLY a JSON object matching this schema:\n" + json.dumps(schema)
        content.append({"type": "text", "text": prompt})
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        r = self.sdk.chat.completions.create(model=self.model, temperature=self.temperature, messages=messages,
                                             response_format={"type": "json_object"})
        return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens


def get_client(provider: str | None = None, **kw) -> LLMClient:
    provider = (provider or os.environ.get("DEFECT_COPILOT_LLM", "ollama")).lower()
    if provider == "ollama":
        return OllamaClient(**kw)
    if provider == "anthropic":
        return AnthropicClient(**kw)
    if provider == "openai":
        return OpenAIClient(**kw)
    raise ValueError(f"Unknown provider {provider!r}. Use ollama, anthropic or openai.")


def ollama_running(host: str = "http://localhost:11434") -> bool:
    try:
        urllib.request.urlopen(host + "/api/tags", timeout=3)
        return True
    except (urllib.error.URLError, OSError):
        return False

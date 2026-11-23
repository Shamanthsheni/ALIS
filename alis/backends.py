"""Language-model backends.

ALIS treats the language model as a replaceable component. Three backends
are provided; all satisfy the same one-method interface, so the pipeline
and the grounding layer are unchanged by the choice.

  AnthropicBackend / OpenAIBackend  — hosted APIs, need a key
  OllamaBackend                     — local model, no network, no key
  EchoBackend                       — deterministic stub for tests and for
                                      demonstrating the system offline

Selection is by environment variable so a deployment can switch without
code changes:  ALIS_BACKEND=ollama ALIS_MODEL=llama3.1
"""
from __future__ import annotations
import json, os, urllib.request


class _HTTPBackend:
    url: str
    def _post(self, payload: dict, headers: dict, timeout: int = 120) -> dict:
        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(),
            headers={"content-type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())


class AnthropicBackend(_HTTPBackend):
    url = "https://api.anthropic.com/v1/messages"
    def __init__(self, model: str = "claude-sonnet-4-5", api_key: str | None = None):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    def complete(self, prompt: str) -> str:
        out = self._post(
            {"model": self.model, "max_tokens": 1500,
             "messages": [{"role": "user", "content": prompt}]},
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        return out["content"][0]["text"]


class OpenAIBackend(_HTTPBackend):
    url = "https://api.openai.com/v1/chat/completions"
    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
    def complete(self, prompt: str) -> str:
        out = self._post(
            {"model": self.model, "messages": [{"role": "user", "content": prompt}]},
            {"authorization": f"Bearer {self.api_key}"})
        return out["choices"][0]["message"]["content"]


class OllamaBackend(_HTTPBackend):
    """Local inference. Install ollama, `ollama pull llama3.1`, no key needed."""
    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434"):
        self.model = model
        self.url = f"{host}/api/generate"
    def complete(self, prompt: str) -> str:
        return self._post({"model": self.model, "prompt": prompt,
                           "stream": False, "format": "json"}, {})["response"]


class EchoBackend:
    """Offline stub. Abstains on every ingredient.

    Used in tests and as a safe default when no model is configured: the
    pipeline then reports that nothing could be established, which is the
    correct output for a system that cannot read the document.
    """
    def complete(self, prompt: str) -> str:
        from .extractor import INGREDIENTS
        return json.dumps({k: {"value": "unclear", "sentence": None, "quote": "",
                               "why": "no language model configured"}
                           for k in INGREDIENTS})


def from_env():
    """Build a backend from ALIS_BACKEND / ALIS_MODEL."""
    name = os.environ.get("ALIS_BACKEND", "").lower()
    model = os.environ.get("ALIS_MODEL")
    if name == "anthropic":
        return AnthropicBackend(model or "claude-sonnet-4-5")
    if name == "openai":
        return OpenAIBackend(model or "gpt-4o-mini")
    if name == "ollama":
        return OllamaBackend(model or "llama3.1")
    return EchoBackend()

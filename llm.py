"""LLM adapter: Gemma 4 through the hosted Gemini API (uses your API key, nothing runs locally).

The agent talks to a tiny interface:

    llm.chat(model, system, tools, history) -> LLMResponse(text, tool_calls, raw)

History is provider-neutral:
    {"role": "user", "text": str}
    {"role": "assistant", "text": str, "tool_calls": [ToolCall], "raw": <model parts or None>}
    {"role": "tool_results", "results": [{"id", "name", "content", "is_error"}]}

Plain REST over the standard library: no extra SDK to install.
"""

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def _ssl_context():
    """Use certifi's certificate bundle when available. Python installed from python.org on macOS
    ships without root certificates, which causes CERTIFICATE_VERIFY_FAILED. Verification stays ON."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list = field(default_factory=list)
    raw: Any = None  # the model's original parts, sent back unchanged next turn


class GemmaLLM:
    def __init__(self, api_key=None, post=None):
        self.api_key = api_key or os.getenv("GEMMA_API_KEY") or os.getenv("GEMINI_API_KEY") \
            or os.getenv("GOOGLE_API_KEY")
        if not self.api_key and post is None:
            raise RuntimeError("No Gemma API key found. Set GEMMA_API_KEY in your environment (see .env.example).")
        self._post = post or self._http_post  # injectable for offline tests
        self._n = 0

    def chat(self, model, system, tools, history):
        payload = {
            "contents": self._contents(system, history),
            "tools": [{"functionDeclarations": [self._declaration(t) for t in tools]}],
        }
        data = self._post(f"{BASE_URL}/models/{model}:generateContent", payload)

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemma returned no answer: {str(data.get('promptFeedback') or data)[:300]}")
        parts = (candidates[0].get("content") or {}).get("parts") or []

        text, calls = "", []
        for p in parts:
            if p.get("thought"):  # internal reasoning, not for display
                continue
            if "text" in p:
                text += p["text"]
            fc = p.get("functionCall")
            if fc:
                self._n += 1
                calls.append(ToolCall(fc.get("id") or f"call_{self._n}", fc.get("name", ""), fc.get("args") or {}))
        return LLMResponse(text, calls, raw=parts)

    @staticmethod
    def _declaration(t):
        decl = {"name": t["name"], "description": t["description"]}
        # The Gemini API rejects an object schema with no properties, so omit it for no-arg tools
        if t["input_schema"].get("properties"):
            decl["parameters"] = t["input_schema"]
        return decl

    @staticmethod
    def _contents(system, history):
        # The system prompt is placed at the start of the first user message, which works on any model
        contents = []
        for i, h in enumerate(history):
            if h["role"] == "user":
                text = f"{system}\n\n{h['text']}" if i == 0 else h["text"]
                contents.append({"role": "user", "parts": [{"text": text}]})
            elif h["role"] == "assistant":
                parts = h.get("raw")
                if not parts:
                    parts = [{"text": h["text"]}] if h["text"] else []
                    parts += [{"functionCall": {"name": c.name, "args": c.input}} for c in h["tool_calls"]]
                contents.append({"role": "model", "parts": parts})
            elif h["role"] == "tool_results":
                contents.append({"role": "user", "parts": [
                    {"functionResponse": {"name": r["name"],
                                          "response": {"error": r["content"]} if r["is_error"]
                                          else {"result": r["content"]}}}
                    for r in h["results"]]})
        return contents

    def _http_post(self, url, payload):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120, context=_ssl_context()) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503) and attempt < 2:  # rate limited / busy: back off and retry
                    time.sleep(2 * (attempt + 1))
                    continue
                hint = {400: " (check the model name and request)", 401: " (invalid API key?)",
                        403: " (API key not allowed for this model?)", 404: " (model name not found?)",
                        429: " (rate limit hit, wait a bit)"}.get(e.code, "")
                raise RuntimeError(f"Gemma API error {e.code}{hint}: {e.read().decode()[:300]}") from e
            except urllib.error.URLError as e:
                hint = ""
                if "CERTIFICATE_VERIFY_FAILED" in str(e.reason):
                    hint = (" Fix: run `pip3 install --upgrade certifi`, or on a Mac with python.org Python run "
                            "'Install Certificates.command' from /Applications/Python 3.x/.")
                raise RuntimeError(f"Cannot reach the Gemma API: {e.reason}.{hint}") from e


def build_llm():
    return GemmaLLM()

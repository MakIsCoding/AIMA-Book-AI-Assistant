"""Gemini provider tuned for the free tier.

* GEMINI_MODELS is an ordered fallback chain; a model that answers 429/503 is put on a
  cooldown (using the server's retry hint when present) and the next model is tried.
* A visitor may supply their own key (BYOK); it is used for that request only.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Iterator

from ..config import settings


class QuotaExhausted(RuntimeError):
    """Every model in the chain is rate limited or unavailable."""


class LLMNotConfigured(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str


_cooldown: dict[tuple[str, str], float] = {}  # (key fingerprint, model) -> unix time it is usable again
_lock = threading.Lock()


def key_configured(key: str | None) -> bool:
    return bool(key) and not key.startswith(("your_", "replace"))


def _retry_delay(exc: Exception) -> float:
    msg = str(exc)
    if getattr(exc, "code", None) in (500, 502, 503, 504) or "UNAVAILABLE" in msg or "Timeout" in type(exc).__name__:
        return 20.0  # transient overload: retry this model soon
    if getattr(exc, "code", None) == 404:
        return 6 * 3600.0  # model name not available on this key
    m = re.search(r"retry(?:Delay| in)[\"':\s]*([0-9.]+)\s*s", msg, re.I)
    if m:
        return min(3600.0, float(m.group(1)) + 1)
    if "per day" in msg.lower() or "PerDay" in msg:
        return 3600.0
    return 65.0


class Gemini:
    def __init__(self, api_key: str | None = None, models: list[str] | None = None):
        from google import genai
        from google.genai import types

        key = api_key or settings.gemini_api_key
        if not key_configured(key):
            raise LLMNotConfigured("No Gemini API key configured.")
        self.key_fp = key[-6:]
        # One attempt with a hard timeout per model: on overload we move down the chain instead of
        # sitting in the SDK's exponential backoff.
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
            timeout=45_000, retry_options=types.HttpRetryOptions(attempts=1)))
        self.models = models or settings.gemini_models

    def _available(self) -> list[str]:
        now = time.time()
        with _lock:
            return [m for m in self.models if _cooldown.get((self.key_fp, m), 0) <= now]

    def _penalize(self, model: str, exc: Exception) -> None:
        with _lock:
            _cooldown[(self.key_fp, model)] = time.time() + _retry_delay(exc)

    def _config(self, system: str, json_schema: dict | None, temperature: float, max_tokens: int):
        from google.genai import types

        kw = dict(system_instruction=system, temperature=temperature, max_output_tokens=max_tokens)
        if json_schema is not None:
            kw.update(response_mime_type="application/json", response_json_schema=json_schema)
        return types.GenerateContentConfig(**kw)

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        name = type(exc).__name__
        return (code in (404, 408, 429, 500, 502, 503, 504) or "RESOURCE_EXHAUSTED" in str(exc)
                or "UNAVAILABLE" in str(exc) or "Timeout" in name or "Connect" in name or "RemoteProtocol" in name)

    def generate(self, system: str, prompt: str, json_schema: dict | None = None, temperature: float = 0.2,
                 max_tokens: int = 4096) -> LLMResult:
        last: Exception | None = None
        for model in self._available():
            try:
                resp = self.client.models.generate_content(
                    model=model, contents=prompt, config=self._config(system, json_schema, temperature, max_tokens))
                text = resp.text or ""
                if text.strip():
                    return LLMResult(text=text, model=model)
                last = RuntimeError("empty response")
            except Exception as exc:  # noqa: BLE001 - SDK raises several error types
                last = exc
                if not self._retryable(exc):
                    raise
                self._penalize(model, exc)
        raise QuotaExhausted(str(last) if last else "All Gemini models are cooling down.")

    RESET = "__reset__"

    def stream(self, system: str, prompt: str, temperature: float = 0.2, max_tokens: int = 4096) -> Iterator[tuple[str, str]]:
        """Yields (model, text_delta). If a model fails mid-answer (overload is common on the free tier),
        yields (RESET, "") so the caller discards the partial text, then continues with the next model."""
        last: Exception | None = None
        for model in self._available():
            sent = False
            try:
                for part in self.client.models.generate_content_stream(
                        model=model, contents=prompt, config=self._config(system, None, temperature, max_tokens)):
                    if part.text:
                        sent = True
                        yield model, part.text
                if sent:
                    return
            except Exception as exc:  # noqa: BLE001
                last = exc
                if not self._retryable(exc):
                    raise
                self._penalize(model, exc)
                if sent:
                    yield self.RESET, ""
        raise QuotaExhausted(str(last) if last else "All Gemini models are cooling down.")


def model_status() -> list[dict]:
    now = time.time()
    with _lock:
        return [{"model": m, "cooling_down_s": max(0, round(_cooldown.get((settings.gemini_api_key[-6:], m), 0) - now))}
                for m in settings.gemini_models]

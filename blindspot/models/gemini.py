"""Gemini adapter using Google's official Gen AI Python SDK."""

from __future__ import annotations

import os
import re
import time

from .base import SYSTEM_PROMPT as SYSTEM, FatalModelError, Model, ModelError, ModelResponse

RETRY_CODES = {408, 429, 500, 502, 503, 504}


def _error_text(exc) -> str:
    return f"{getattr(exc, 'message', '')} {getattr(exc, 'details', '')} {exc}"


def _is_daily_quota(exc) -> bool:
    """Free-tier daily quotas (e.g. GenerateRequestsPerDayPerProjectPerModel-FreeTier) won't reset mid-run."""
    return "perday" in _error_text(exc).lower().replace("_", "")


def _retry_delay(exc, attempt: int) -> float:
    """The server's suggested wait ("retry in 12.5s" / retryDelay: '12s'), else exponential backoff."""
    m = re.search(r"retry(?:Delay['\"]?\s*[:=]\s*['\"]?| in )(\d+(?:\.\d+)?)s", _error_text(exc))
    return min(60.0, float(m.group(1)) + 1) if m else min(60.0, 2.0 * 2 ** attempt)


class GeminiModel(Model):
    DEFAULT_MODEL = "gemini-3.8-flash"

    def __init__(self, model: str | None = None, max_output_tokens: int = 16000, attempts: int = 5,
                 sleep=time.sleep):
        self.model = model or os.environ.get("GEMINI_MODEL") or self.DEFAULT_MODEL
        self.name = self.model
        self.max_output_tokens = max_output_tokens
        self.attempts = attempts      # rate limits and transient server errors are retried
        self._sleep = sleep
        self._client = None

    @property
    def client(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise FatalModelError("Gemini support requires google-genai; reinstall BlindSpot dependencies") from exc
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise FatalModelError("no Gemini credentials: set GEMINI_API_KEY in .env")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def answer(self, prompt, image_png, task) -> ModelResponse:
        from google.genai import errors, types

        contents = []
        if image_png is not None:
            contents.append(types.Part.from_bytes(data=image_png, mime_type="image/png"))
        contents.append(prompt)
        config = types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=self.max_output_tokens)
        for attempt in range(self.attempts):
            try:
                response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                break
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                message = getattr(exc, "message", str(exc))
                if code in (401, 403):
                    raise FatalModelError("authentication or permission failed: check GEMINI_API_KEY and model access") from exc
                if code == 404:
                    raise FatalModelError(f"Gemini model not found or unavailable to this key: {self.model}") from exc
                if code == 429 and _is_daily_quota(exc):
                    raise FatalModelError(f"daily free-tier quota used up for {self.model}; re-run later (only "
                                          "missing tasks are retried) or choose another Gemini model") from exc
                if code not in RETRY_CODES:
                    raise ModelError(f"Gemini API error {code}: {message}") from exc
                if attempt == self.attempts - 1:
                    what = "rate limit reached" if code == 429 else f"API error {code}: {message}"
                    raise ModelError(f"Gemini {what} (after {self.attempts} attempts)") from exc
                self._sleep(_retry_delay(exc, attempt))
            except (TimeoutError, OSError) as exc:
                if attempt == self.attempts - 1:
                    raise ModelError(f"Gemini connection error: {exc}") from exc
                self._sleep(_retry_delay(exc, attempt))

        text = response.text or ""
        if not text.strip():
            feedback = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            if feedback:
                raise ModelError(f"Gemini blocked the prompt: {feedback}")
            raise ModelError("Gemini returned no text answer")

        usage_metadata = getattr(response, "usage_metadata", None)
        usage = {}
        if usage_metadata:
            usage = {
                "input_tokens": getattr(usage_metadata, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(usage_metadata, "candidates_token_count", 0) or 0,
            }
        candidates = getattr(response, "candidates", None) or []
        finish_reason = getattr(candidates[0], "finish_reason", "") if candidates else ""
        finish_reason = getattr(finish_reason, "name", None) or str(finish_reason)
        return ModelResponse(text=text, served_model=self.model, stop_reason=finish_reason, usage=usage)

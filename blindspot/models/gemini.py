"""Gemini adapter using Google's official Gen AI Python SDK."""

from __future__ import annotations

import os

from .base import FatalModelError, Model, ModelError, ModelResponse

SYSTEM = ("You are being evaluated on reading images precisely. Look carefully at the image, "
         "think as needed, then give your final answer in the requested format.")


class GeminiModel(Model):
    DEFAULT_MODEL = "gemini-3.8-flash"

    def __init__(self, model: str | None = None, max_output_tokens: int = 16000):
        self.model = model or os.environ.get("GEMINI_MODEL") or self.DEFAULT_MODEL
        self.name = self.model
        self.max_output_tokens = max_output_tokens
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
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM,
                    max_output_tokens=self.max_output_tokens,
                ),
            )
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            message = getattr(exc, "message", str(exc))
            if code in (401, 403):
                raise FatalModelError("authentication or permission failed: check GEMINI_API_KEY and model access") from exc
            if code == 404:
                raise FatalModelError(f"Gemini model not found or unavailable to this key: {self.model}") from exc
            if code == 429:
                raise ModelError("Gemini rate limit reached") from exc
            raise ModelError(f"Gemini API error {code}: {message}") from exc
        except (TimeoutError, OSError) as exc:
            raise ModelError(f"Gemini connection error: {exc}") from exc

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

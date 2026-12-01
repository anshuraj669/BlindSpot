"""OpenAI adapter (OpenAI Python SDK, Responses API)."""

from __future__ import annotations

import base64
import os

import openai

from .base import FatalModelError, Model, ModelError, ModelResponse

# Same instructions as the Claude adapter, so both models are tested on equal terms.
SYSTEM = ("You are being evaluated on reading images precisely. Look carefully at the image, "
          "think as needed, then give your final answer in the requested format.")


class OpenAIModel(Model):
    # Override per run with `--model openai:<model-id>` or the OPENAI_MODEL environment variable.
    DEFAULT_MODEL = "gpt-5.5"

    def __init__(self, model: str | None = None, effort: str = "medium", max_tokens: int = 16000):
        self.model = model or os.environ.get("OPENAI_MODEL") or self.DEFAULT_MODEL
        self.name = self.model if effort == "medium" else f"{self.model}@{effort}"
        self.effort = effort
        self.max_tokens = max_tokens
        self._client: openai.OpenAI | None = None

    @property
    def client(self) -> openai.OpenAI:
        if self._client is None:
            try:
                # Credentials: OPENAI_API_KEY (read from the environment or .env).
                self._client = openai.OpenAI(max_retries=4)
            except openai.OpenAIError as e:
                raise FatalModelError("no OpenAI credentials: set OPENAI_API_KEY in .env") from e
        return self._client

    def answer(self, prompt, image_png, task) -> ModelResponse:
        content = []
        if image_png is not None:
            b64 = base64.standard_b64encode(image_png).decode("ascii")
            content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}", "detail": "high"})
        content.append({"type": "input_text", "text": prompt})
        try:
            resp = self.client.responses.create(
                model=self.model, instructions=SYSTEM, max_output_tokens=self.max_tokens,
                reasoning={"effort": self.effort},
                input=[{"role": "user", "content": content}],
            )
        except openai.AuthenticationError as e:
            raise FatalModelError("authentication failed: check OPENAI_API_KEY") from e
        except openai.NotFoundError as e:
            raise FatalModelError(f"model not found or not available to this key: {self.model}") from e
        except openai.PermissionDeniedError as e:
            raise FatalModelError(f"permission denied for {self.model}: {e.message}") from e
        except openai.BadRequestError as e:
            raise ModelError(f"bad request: {e.message}") from e
        except openai.RateLimitError as e:
            raise ModelError("rate limited (after retries)") from e
        except openai.APIStatusError as e:
            raise ModelError(f"API error {e.status_code}: {e.message}") from e
        except openai.APIConnectionError as e:
            raise ModelError(f"connection error: {e}") from e

        refusals = [c.refusal for item in resp.output if item.type == "message"
                    for c in item.content if c.type == "refusal"]
        if refusals:
            raise ModelError(f"refusal: {refusals[0][:200]}")
        if resp.status == "incomplete":
            reason = getattr(resp.incomplete_details, "reason", "") or "unknown"
            raise ModelError(f"incomplete response ({reason})")

        usage = {}
        if resp.usage:
            usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        # The API reports a dated snapshot (e.g. gpt-5.5-2026-04-23). Record the requested
        # name when it is that same model, so the report doesn't mistake it for a fallback.
        served = self.model if (resp.model or "").startswith(self.model) else (resp.model or self.model)
        return ModelResponse(text=resp.output_text or "", served_model=served,
                             stop_reason=resp.status or "", usage=usage)

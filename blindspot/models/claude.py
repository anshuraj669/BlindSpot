"""Claude adapter (Anthropic Python SDK)."""

from __future__ import annotations

import base64

import anthropic

from .base import FatalModelError, Model, ModelError, ModelResponse

SYSTEM = ("You are being evaluated on reading images precisely. Look carefully at the image, "
          "think as needed, then give your final answer in the requested format.")


class ClaudeModel(Model):
    DEFAULT_MODEL = "claude-opus-5-5"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium",
                 fallbacks: bool = True, max_tokens: int = 16000):
        self.model = model
        self.name = model if effort == "medium" else f"{model}@{effort}"
        self.effort = effort
        self.fallbacks = fallbacks
        self.max_tokens = max_tokens
        # Credentials: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth login` profile.
        self.client = anthropic.Anthropic(max_retries=4)

    def answer(self, prompt, image_png, task) -> ModelResponse:
        content = []
        if image_png is not None:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": base64.standard_b64encode(image_png).decode("ascii")}})
        content.append({"type": "text", "text": prompt})
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
                      output_config={"effort": self.effort},
                      messages=[{"role": "user", "content": content}])
        try:
            if self.fallbacks:
                # If a safety classifier declines, the API retries on a fallback model.
                # The serving model is recorded so the report can exclude those answers.
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
        except anthropic.BadRequestError as e:
            raise ModelError(f"bad request: {e.message}") from e
        except anthropic.AuthenticationError as e:
            raise FatalModelError("authentication failed: check ANTHROPIC_API_KEY") from e
        except anthropic.NotFoundError as e:
            raise FatalModelError(f"model not found: {self.model}") from e
        except anthropic.RateLimitError as e:
            raise ModelError("rate limited (after retries)") from e
        except anthropic.APIStatusError as e:
            raise ModelError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise ModelError(f"connection error: {e}") from e
        except TypeError as e:  # SDK raises this when no credentials are configured at all
            if "authentication" in str(e).lower():
                raise FatalModelError("no Anthropic credentials: export ANTHROPIC_API_KEY=...") from e
            raise

        if resp.stop_reason == "refusal":
            raise ModelError("refusal")
        text = "".join(b.text for b in resp.content if b.type == "text")
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return ModelResponse(text=text, served_model=resp.model, stop_reason=resp.stop_reason or "", usage=usage)

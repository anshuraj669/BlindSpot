"""Ollama adapter using its local HTTP chat API; no extra package required."""

from __future__ import annotations

import base64
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .base import FatalModelError, Model, ModelError, ModelResponse

SYSTEM = ("You are being evaluated on reading images precisely. Inspect the image and follow the user's "
          "answer format exactly. Do not include analysis or explanation. Return only the requested answer, "
          "ending with the required ANSWER: line.")


class OllamaModel(Model):
    def __init__(self, model: str | None = None, host: str | None = None, timeout: int = 300):
        self.model = model or os.environ.get("OLLAMA_MODEL") or "llava"
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.name = f"ollama:{self.model}"
        self.timeout = timeout

    def answer(self, prompt: str, image_png: bytes | None, task: dict) -> ModelResponse:
        message = {"role": "user", "content": prompt}
        if image_png is not None:
            message["images"] = [base64.b64encode(image_png).decode("ascii")]
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, message],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": 512},
        }).encode("utf-8")
        request = Request(f"{self.host}/api/chat", data=payload,
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 404:
                raise FatalModelError(f"Ollama model not found: {self.model}; pull it with `ollama pull {self.model}`") from exc
            raise ModelError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except TimeoutError as exc:
            raise ModelError(f"Ollama timed out after {self.timeout}s; try a smaller or faster model") from exc
        except (URLError, OSError) as exc:
            raise FatalModelError(f"cannot reach Ollama at {self.host}; start Ollama and check OLLAMA_HOST") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise ModelError(f"invalid response from Ollama: {exc}") from exc

        message = result.get("message") or {}
        text = message.get("content")
        if not isinstance(text, str):
            raise ModelError("Ollama returned no message content")
        return ModelResponse(text=text, served_model=result.get("model", self.model),
                             stop_reason=result.get("done_reason", ""), usage={
                                 "input_tokens": result.get("prompt_eval_count", 0),
                                 "output_tokens": result.get("eval_count", 0),
                             })

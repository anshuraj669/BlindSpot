"""Ollama adapter using its local HTTP chat API; no extra package required."""

from __future__ import annotations

import base64
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .base import SYSTEM_PROMPT, FatalModelError, Model, ModelError, ModelResponse


def ollama_host(host: str | None = None) -> str:
    return (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")


def _get_json(url: str, payload: dict | None = None, timeout: float = 5) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
    with urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def installed_models(host: str | None = None) -> list[str]:
    """Names of the models installed in Ollama. Raises OSError/URLError if Ollama is unreachable."""
    tags = _get_json(f"{ollama_host(host)}/api/tags")
    return [m["name"] for m in tags.get("models", []) if m.get("name")]


def supports_vision(name: str, host: str | None = None) -> bool | None:
    """True/False from Ollama's model capabilities; None if this Ollama version doesn't report them."""
    try:
        caps = _get_json(f"{ollama_host(host)}/api/show", {"model": name}).get("capabilities")
    except (URLError, OSError, ValueError):
        return None
    return None if caps is None else "vision" in caps


def vision_models(host: str | None = None) -> list[str]:
    return [m for m in installed_models(host) if supports_vision(m, host) is not False]


class OllamaModel(Model):
    def __init__(self, model: str | None = None, host: str | None = None, timeout: int = 300,
                 max_tokens: int = 4096):
        self.host = ollama_host(host)
        self.model = model or os.environ.get("OLLAMA_MODEL") or self._default_model()
        self.name = f"ollama:{self.model}"
        self.timeout = timeout
        self.max_tokens = max_tokens

    def _default_model(self) -> str:
        """The first installed vision model, so `--model ollama` works without naming one."""
        try:
            models = installed_models(self.host)
        except (URLError, OSError, ValueError) as exc:
            raise FatalModelError(f"cannot reach Ollama at {self.host}; start Ollama and check OLLAMA_HOST") from exc
        vision = [m for m in models if supports_vision(m, self.host) is not False]
        if not vision:
            have = ", ".join(models) or "none"
            raise FatalModelError(f"no vision model installed in Ollama (installed: {have}); "
                                  "install one, e.g. `ollama pull qwen2.5vl:7b`, or pass --model ollama:<name>")
        return vision[0]

    def answer(self, prompt: str, image_png: bytes | None, task: dict) -> ModelResponse:
        message = {"role": "user", "content": prompt}
        if image_png is not None:
            message["images"] = [base64.b64encode(image_png).decode("ascii")]
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, message],
            "stream": False,
            "options": {"temperature": 0, "num_predict": self.max_tokens},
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
        if result.get("done_reason") == "length":
            raise ModelError(f"incomplete response (hit the {self.max_tokens}-token limit)")
        return ModelResponse(text=text, served_model=result.get("model", self.model),
                             stop_reason=result.get("done_reason", ""), usage={
                                 "input_tokens": result.get("prompt_eval_count", 0),
                                 "output_tokens": result.get("eval_count", 0),
                             })

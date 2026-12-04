"""Model adapters. A model spec is "<provider>[:<model-id>]", e.g.

    claude                      -> Claude Opus 5.5 (default)
    claude:claude-sonnet-5-5    -> a specific Claude model
    openai                      -> OpenAI default (gpt-5.5, or $OPENAI_MODEL)
    openai:<model-id>           -> a specific OpenAI model
    gemini                      -> Gemini Flash (default)
    gemini:<model-id>           -> a specific Gemini model
    ollama                      -> first installed Ollama vision model (or $OLLAMA_MODEL)
    ollama:<model-id>           -> a specific local Ollama model (e.g. qwen2.5vl:7b)
    random                      -> random-guess baseline (no API)
    oracle                      -> returns the reference answer (pipeline self-test)

Adding a provider = one class implementing `Model.answer` plus one line in PROVIDERS.
"""

from __future__ import annotations

from .base import FatalModelError, Model, ModelError, ModelResponse
from .baselines import OracleModel, RandomModel


def _claude(model_id: str | None, **opts) -> Model:
    from .claude import ClaudeModel  # imported lazily so baselines work without the SDK configured
    return ClaudeModel(model=model_id or ClaudeModel.DEFAULT_MODEL, **opts)


def _openai(model_id: str | None, **opts) -> Model:
    from .openai_model import OpenAIModel  # lazy: the openai package is only needed for this provider
    return OpenAIModel(model=model_id, **opts)


def _gemini(model_id: str | None, **opts) -> Model:
    from .gemini import GeminiModel  # lazy: keep other providers usable without Gemini SDK imports
    return GeminiModel(model=model_id, **opts)


def _ollama(model_id: str | None, **opts) -> Model:
    from .ollama import OllamaModel
    return OllamaModel(model=model_id, **opts)


PROVIDERS = {
    "claude": _claude,
    "openai": _openai,
    "gemini": _gemini,
    "ollama": _ollama,
    "random": lambda model_id, **o: RandomModel(seed=int(model_id or 0)),
    "oracle": lambda model_id, **o: OracleModel(),
}


def make_model(spec: str, **opts) -> Model:
    provider, _, model_id = spec.partition(":")
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; available: {', '.join(PROVIDERS)}")
    return PROVIDERS[provider](model_id or None, **opts)


__all__ = ["FatalModelError", "Model", "ModelError", "ModelResponse", "make_model", "PROVIDERS"]

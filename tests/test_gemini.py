"""Gemini adapter behavior with a fake SDK client; no network or API key is used."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from blindspot.models import FatalModelError, ModelError, make_model
from blindspot.models.gemini import GeminiModel


def install_fake_genai(monkeypatch, client):
    google = ModuleType("google")
    google.__path__ = []
    genai = ModuleType("google.genai")
    genai.Client = lambda api_key: client
    errors = ModuleType("google.genai.errors")

    class APIError(Exception):
        def __init__(self, code, message="failure"):
            self.code = code
            self.message = message
            super().__init__(message)

    errors.APIError = APIError
    types = ModuleType("google.genai.types")
    types.Part = SimpleNamespace(from_bytes=lambda **kwargs: ("image", kwargs))
    types.GenerateContentConfig = lambda **kwargs: kwargs
    genai.errors = errors
    genai.types = types
    google.genai = genai
    for name, module in (("google", google), ("google.genai", genai),
                         ("google.genai.errors", errors), ("google.genai.types", types)):
        monkeypatch.setitem(sys.modules, name, module)
    return errors.APIError


def test_gemini_model_spec_and_image_answer(monkeypatch):
    seen = {}
    response = SimpleNamespace(
        text="The dial reads 42 psi.\nANSWER: 42",
        usage_metadata=SimpleNamespace(prompt_token_count=18, candidates_token_count=7),
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
    )
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: (seen.update(kwargs) or response)))
    install_fake_genai(monkeypatch, client)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    model = make_model("gemini:gemini-test-vision")
    result = model.answer("Read the dial", b"png-bytes", {})

    assert isinstance(model, GeminiModel)
    assert seen["model"] == "gemini-test-vision"
    assert seen["contents"][0] == ("image", {"data": b"png-bytes", "mime_type": "image/png"})
    assert seen["contents"][1] == "Read the dial"
    assert seen["config"]["system_instruction"]
    assert result.text.endswith("ANSWER: 42")
    assert result.served_model == "gemini-test-vision"
    assert result.stop_reason == "STOP"
    assert result.usage == {"input_tokens": 18, "output_tokens": 7}


def test_gemini_auth_error_is_fatal(monkeypatch):
    api_error = install_fake_genai(monkeypatch, SimpleNamespace())
    model = GeminiModel(model="gemini-test")
    model._client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: (_ for _ in ()).throw(api_error(403, "invalid key"))))

    with pytest.raises(FatalModelError, match="GEMINI_API_KEY"):
        model.answer("question", None, {})


def test_gemini_empty_response_is_a_model_error(monkeypatch):
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(text="")))
    install_fake_genai(monkeypatch, client)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    with pytest.raises(ModelError, match="no text answer"):
        GeminiModel().answer("question", None, {})


def test_gemini_requires_api_key(monkeypatch):
    client = SimpleNamespace()
    install_fake_genai(monkeypatch, client)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(FatalModelError, match="GEMINI_API_KEY"):
        GeminiModel().answer("question", None, {})

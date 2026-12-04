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


def _flaky_client(errors_then_ok, response):
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        if len(calls) <= len(errors_then_ok):
            raise errors_then_ok[len(calls) - 1]
        return response
    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), calls


def test_gemini_retries_rate_limits_and_server_errors(monkeypatch):
    api_error = install_fake_genai(monkeypatch, SimpleNamespace())
    ok = SimpleNamespace(text="ANSWER: 7", usage_metadata=None, candidates=[])
    client, calls = _flaky_client([api_error(429, "Please retry in 3.2s."), api_error(503, "overloaded")], ok)
    waits = []
    model = GeminiModel(model="gemini-test", sleep=waits.append)
    model._client = client

    assert model.answer("q", None, {}).text == "ANSWER: 7"
    assert len(calls) == 3
    assert waits[0] == pytest.approx(4.2)        # the server's suggested delay (+1s)
    assert waits[1] > 0                          # exponential backoff otherwise


def test_gemini_daily_quota_stops_the_run_without_retrying(monkeypatch):
    api_error = install_fake_genai(monkeypatch, SimpleNamespace())
    daily = api_error(429, "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    client, calls = _flaky_client([daily] * 5, None)
    model = GeminiModel(model="gemini-test", sleep=lambda s: pytest.fail("must not wait"))
    model._client = client

    with pytest.raises(FatalModelError, match="daily free-tier quota"):
        model.answer("q", None, {})
    assert len(calls) == 1


def test_gemini_gives_up_after_the_last_attempt(monkeypatch):
    api_error = install_fake_genai(monkeypatch, SimpleNamespace())
    client, calls = _flaky_client([api_error(429, "slow down")] * 9, None)
    model = GeminiModel(model="gemini-test", attempts=3, sleep=lambda s: None)
    model._client = client

    with pytest.raises(ModelError, match="rate limit reached .after 3 attempts") as exc:
        model.answer("q", None, {})
    assert not isinstance(exc.value, FatalModelError) and len(calls) == 3

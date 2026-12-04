"""Local UI routes: provider credentials stay server-side and runs use the selection."""

from __future__ import annotations

import json
import io
from types import SimpleNamespace
from pathlib import Path

import pytest

from blindspot import web


class FakeConnection:
    def __init__(self, request_bytes: bytes):
        self.input = io.BytesIO(request_bytes)
        self.output = io.BytesIO()

    def makefile(self, mode, buffering=None):
        return self.input if "r" in mode else self.output

    def sendall(self, data):
        self.output.write(data)


def invoke_ui(method: str, path: str, payload: dict | None = None, origin: str | None = None):
    headers = ["Host: 127.0.0.1:8000", "Connection: close"]
    body = b""
    if payload is not None:
        body = json.dumps(payload).encode()
        headers.extend(["Content-Type: application/json", f"Content-Length: {len(body)}"])
    if origin:
        headers.append(f"Origin: {origin}")
    request_bytes = f"{method} {path} HTTP/1.1\r\n".encode() + "\r\n".join(headers).encode() + b"\r\n\r\n" + body
    connection = FakeConnection(request_bytes)
    server = SimpleNamespace(server_name="localhost", server_port=8000)
    web.Handler(connection, ("127.0.0.1", 12345), server)
    response = connection.output.getvalue()
    head, response_body = response.split(b"\r\n\r\n", 1)
    status = int(head.split(b"\r\n", 1)[0].split()[1])
    return status, response_body


def test_status_only_exposes_credential_presence(monkeypatch):
    secret = "sk-test-secret-must-not-leak"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(web, "ollama_status", lambda: {"available": False, "host": "local", "models": []})

    status_code, response_body = invoke_ui("GET", "/api/status")
    body = response_body.decode()

    assert status_code == 200
    assert secret not in body
    status = json.loads(body)
    assert status["providers"]["openai"]["configured"] is True
    assert status["providers"]["claude"]["configured"] is False
    assert status["providers"]["gemini"]["configured"] is False


@pytest.mark.parametrize(
    ("provider", "env_key", "model", "prefix"),
    [
        ("claude", "ANTHROPIC_API_KEY", "claude-sonnet-5-5", "claude:"),
        ("openai", "OPENAI_API_KEY", "gpt-5.4-mini", "openai:"),
        ("gemini", "GEMINI_API_KEY", "gemini-3.8-flash", "gemini:"),
    ],
)
def test_cloud_provider_run_uses_selected_model_and_scene_count(
    monkeypatch, tmp_path, provider, env_key, model, prefix
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(env_key, "test-key")
    monkeypatch.setattr(web, "list_families", lambda: [type("Family", (), {"name": "gauges"})()])
    generated, evaluated, constructed = {}, {}, {}

    def fake_generate(config, run_dir):
        generated.update(config=config, run_dir=run_dir)

    def fake_model(spec, **options):
        constructed.update(spec=spec, options=options)
        return object()

    def fake_eval(run_dir, model_obj, **options):
        evaluated.update(run_dir=run_dir, model=model_obj, options=options)
        return Path("results") / "selected.jsonl"

    def fake_report(run_dir):
        report = Path(run_dir) / "report" / "index.html"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("<html>report</html>")
        return report

    monkeypatch.setattr(web, "generate", fake_generate)
    monkeypatch.setattr(web, "make_model", fake_model)
    monkeypatch.setattr(web, "run_eval", fake_eval)
    monkeypatch.setattr(web, "build_report", fake_report)

    status, response_body = invoke_ui("POST", "/api/run", {"provider": provider, "model": model, "scenes": 1})
    result = json.loads(response_body)

    assert status == 200
    assert generated["config"].n_scenes == 1
    assert generated["config"].families == ["gauges"]
    assert constructed["spec"] == f"{prefix}{model}"
    if provider in ("claude", "openai"):
        assert constructed["options"]["effort"] == "medium"
    else:
        assert constructed["options"] == {}
    assert evaluated["options"] == {"workers": 1}
    assert result["report_url"].endswith("/report/index.html")
    assert result["error"] is None


def test_missing_cloud_key_is_reported_before_generation(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(web, "generate", lambda *args: pytest.fail("generation should not start"))

    status, response_body = invoke_ui("POST", "/api/run", {"provider": "openai", "model": "gpt-5.5", "scenes": 1})
    result = json.loads(response_body)

    assert status == 400
    assert "OPENAI_API_KEY" in result["error"]


def test_missing_gemini_key_is_reported_before_generation(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(web, "generate", lambda *args: pytest.fail("generation should not start"))

    status, response_body = invoke_ui("POST", "/api/run", {"provider": "gemini", "model": "gemini-3.8-flash", "scenes": 1})
    result = json.loads(response_body)

    assert status == 400
    assert "GEMINI_API_KEY" in result["error"]


def test_provider_auth_error_returns_report_link_and_error(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "configured-but-invalid-test-key")
    monkeypatch.setattr(web, "list_families", lambda: [type("Family", (), {"name": "gauges"})()])
    monkeypatch.setattr(web, "generate", lambda *args: None)
    monkeypatch.setattr(web, "make_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(web, "run_eval", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("401 invalid API key")))

    def fake_report(run_dir):
        report = Path(run_dir) / "report" / "index.html"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("<html>report</html>")
        return report

    monkeypatch.setattr(web, "build_report", fake_report)
    status, response_body = invoke_ui("POST", "/api/run", {"provider": "openai", "model": "gpt-5.5", "scenes": 1})
    result = json.loads(response_body)

    assert status == 200
    assert result["error"] == "401 invalid API key"
    assert result["report_url"].endswith("/report/index.html")
    assert "configured-but-invalid-test-key" not in response_body.decode()


def test_invalid_origin_is_rejected(monkeypatch):
    monkeypatch.setattr(web, "generate", lambda *args: pytest.fail("request should be rejected"))

    status, response_body = invoke_ui(
        "POST", "/api/run", {"provider": "openai", "model": "gpt-5.5", "scenes": 1}, origin="http://attacker.invalid"
    )
    result = json.loads(response_body)

    assert status == 403
    assert "local BlindSpot page" in result["error"]

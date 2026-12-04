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
    generated, evaluated, constructed = {}, [], []

    def fake_generate(config, run_dir):
        generated.update(config=config, run_dir=run_dir)

    def fake_model(spec, **options):
        constructed.append({"spec": spec, "options": options})
        return spec

    def fake_eval(run_dir, model_obj, **options):
        evaluated.append({"model": model_obj, "options": options})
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

    status, response_body = invoke_ui("POST", "/api/run", {"provider": provider, "model": model, "scenes": 1,
                                                           "seed": 1234, "text_only": True})
    result = json.loads(response_body)

    assert status == 200
    assert generated["config"].n_scenes == 1
    assert generated["config"].families == ["gauges"]
    assert generated["config"].seed == 1234 and result["seed"] == 1234
    assert [c["spec"] for c in constructed] == [f"{prefix}{model}", "random"]
    if provider in ("claude", "openai"):
        assert constructed[0]["options"]["effort"] == "medium"
    else:
        assert constructed[0]["options"] == {}
    # the model, then the random baseline, then the model again without the image
    assert [e["model"] for e in evaluated] == [f"{prefix}{model}", "random", f"{prefix}{model}"]
    assert evaluated[0]["options"]["workers"] == 1 and "text_only" not in evaluated[0]["options"]
    assert evaluated[2]["options"]["text_only"] is True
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


def _fake_pipeline(monkeypatch, tmp_path, run_eval):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(web, "list_families", lambda: [type("Family", (), {"name": "gauges"})()])
    monkeypatch.setattr(web, "ollama_status", lambda: {"available": True, "host": "local",
                                                       "models": ["vis:1"], "vision": ["vis:1"]})
    seeds = []
    monkeypatch.setattr(web, "generate", lambda config, run_dir: seeds.append(config.seed))
    monkeypatch.setattr(web, "make_model", lambda spec, **options: spec)
    monkeypatch.setattr(web, "run_eval", run_eval)

    def fake_report(run_dir):
        report = Path(run_dir) / "report" / "index.html"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("<html>report</html>")
        return report

    monkeypatch.setattr(web, "build_report", fake_report)
    return seeds


def test_blank_seed_gives_new_pictures_each_run_and_baseline_can_be_skipped(monkeypatch, tmp_path):
    models = []
    seeds = _fake_pipeline(monkeypatch, tmp_path, lambda run_dir, model, **o: models.append(model) or Path("r.jsonl"))
    for _ in range(2):
        status, body = invoke_ui("POST", "/api/run", {"provider": "ollama", "model": "vis:1", "scenes": 1,
                                                      "baseline": False})
        assert status == 200 and json.loads(body)["error"] is None
    assert len(set(seeds)) == 2           # no fixed seed: different pictures each time
    assert models == ["ollama:vis:1", "ollama:vis:1"]   # no baseline, no text-only


def test_scene_limit_and_bad_seed_are_rejected(monkeypatch, tmp_path):
    _fake_pipeline(monkeypatch, tmp_path, lambda *a, **o: pytest.fail("should not run"))
    status, body = invoke_ui("POST", "/api/run", {"provider": "ollama", "model": "vis:1", "scenes": web.MAX_SCENES + 1})
    assert status == 400 and str(web.MAX_SCENES) in json.loads(body)["error"]
    status, body = invoke_ui("POST", "/api/run", {"provider": "ollama", "model": "vis:1", "scenes": 1, "seed": -5})
    assert status == 400 and "Seed" in json.loads(body)["error"]


def test_progress_is_reported_while_a_run_is_in_flight(monkeypatch, tmp_path):
    seen = []

    def fake_eval(run_dir, model, on_progress=None, **o):
        on_progress(3, 10, 2, 1)
        status, body = invoke_ui("GET", "/api/progress?job=job-1")
        seen.append(json.loads(body))
        return Path("r.jsonl")

    _fake_pipeline(monkeypatch, tmp_path, fake_eval)
    invoke_ui("POST", "/api/run", {"provider": "ollama", "model": "vis:1", "scenes": 1, "job": "job-1",
                                   "baseline": False})
    assert seen[0]["done"] == 3 and seen[0]["total"] == 10 and seen[0]["correct"] == 2 and seen[0]["errors"] == 1
    assert seen[0]["phase"].startswith("Evaluating ollama:vis:1")
    status, body = invoke_ui("GET", "/api/progress?job=job-1")
    assert json.loads(body)["phase"] == "Finished"

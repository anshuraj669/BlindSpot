"""Local browser UI for evaluating vision models with Ollama, Claude, OpenAI, or Gemini."""

from __future__ import annotations

import json
import mimetypes
import os
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from blindspot.core.family import list_families
from blindspot.core.generate import GenerateConfig, generate
from blindspot.eval.runner import run_eval
from blindspot.models import make_model
from blindspot.report.build import build_report

from blindspot.web_page import PAGE


def ollama_status() -> dict:
    host = (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    try:
        with urlopen(f"{host}/api/tags", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = [item["name"] for item in payload.get("models", []) if item.get("name")]
        return {"available": True, "host": host, "models": models}
    except (URLError, TimeoutError, OSError, ValueError):
        return {"available": False, "host": host, "models": []}


def provider_status() -> dict:
    """Expose credential presence only; never return secret values to the browser."""
    return {
        "ollama": ollama_status(),
        "providers": {
            "claude": {
                "configured": bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")),
                "default_model": "claude-opus-5-5",
            },
            "openai": {
                "configured": bool(os.environ.get("OPENAI_API_KEY")),
                "default_model": os.environ.get("OPENAI_MODEL") or "gpt-5.5",
            },
            "gemini": {
                "configured": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
                "default_model": os.environ.get("GEMINI_MODEL") or "gemini-3.8-flash",
            },
        },
    }


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/app.js":
            body = (Path(__file__).with_name("web_ui.js")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            self._json(200, provider_status())
        elif self.path.startswith("/runs/"):
            base = (Path.cwd() / "runs").resolve()
            target = (base / self.path.removeprefix("/runs/")).resolve()
            if base not in target.parents or not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/api/run":
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        request_origin = f"http://{self.headers.get('Host', '')}"
        if origin and origin.rstrip("/") != request_origin.rstrip("/"):
            self._json(403, {"error": "Requests must come from this local BlindSpot page."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            scenes = int(body.get("scenes", 1))
            provider = str(body.get("provider", "ollama"))
            model_name = str(body.get("model", "")).strip()
            if not 1 <= scenes <= 6:
                raise ValueError("Scenes must be between 1 and 6")
            if provider == "ollama":
                if model_name not in ollama_status()["models"]:
                    raise ValueError("Choose an installed Ollama model and make sure Ollama is running")
                model_spec = f"ollama:{model_name}"
            elif provider == "claude":
                if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                    raise ValueError("Anthropic credentials are missing. Add ANTHROPIC_API_KEY to .env and restart BlindSpot.")
                if not model_name:
                    raise ValueError("Enter a Claude model ID.")
                model_spec = f"claude:{model_name}"
            elif provider == "openai":
                if not os.environ.get("OPENAI_API_KEY"):
                    raise ValueError("OpenAI credentials are missing. Add OPENAI_API_KEY to .env and restart BlindSpot.")
                if not model_name:
                    raise ValueError("Enter an OpenAI model ID.")
                model_spec = f"openai:{model_name}"
            elif provider == "gemini":
                if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                    raise ValueError("Gemini credentials are missing. Add GEMINI_API_KEY to .env and restart BlindSpot.")
                if not model_name:
                    raise ValueError("Enter a Gemini model ID.")
                model_spec = f"gemini:{model_name}"
            else:
                raise ValueError("Choose Ollama, Claude, OpenAI, or Gemini.")
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            run_dir = Path("runs") / f"ui-{stamp}"
            families = [f.name for f in list_families()]
            generate(GenerateConfig(families=families, n_scenes=scenes, seed=0), run_dir)
            # Make the generated scene data immediately reportable, even if a
            # fatal model error interrupts evaluation before any answer is saved.
            report = build_report(run_dir)
            result_path = None
            evaluation_error = None
            try:
                options = {"effort": "medium"} if provider in ("claude", "openai") else {}
                if provider == "claude":
                    options["fallbacks"] = False
                result_path = run_eval(run_dir, make_model(model_spec, **options), workers=1)
            except (Exception, SystemExit) as exc:
                evaluation_error = str(exc) or exc.__class__.__name__
            try:
                report = build_report(run_dir)
            except Exception as exc:
                message = f"Report refresh failed: {exc}"
                evaluation_error = (evaluation_error + "; " if evaluation_error else "") + message
            summary = (f"Evaluation results: {result_path.as_posix()}" if result_path
                       else "No evaluation result file was completed.")
            self._json(200, {"run_dir": run_dir.as_posix(), "report_url": "/" + report.as_posix(),
                             "summary": summary, "error": evaluation_error})
        except Exception as exc:
            self._json(400, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:
        print(f"[BlindSpot UI] {self.address_string()} - {format % args}")


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"BlindSpot UI: http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

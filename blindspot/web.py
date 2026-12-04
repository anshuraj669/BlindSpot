"""Local browser UI for evaluating vision models with Ollama, Claude, OpenAI, or Gemini."""

from __future__ import annotations

import json
import mimetypes
import os
import random
import re
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError

from blindspot.core.family import list_families
from blindspot.core.generate import GenerateConfig, generate
from blindspot.eval.runner import run_eval
from blindspot.models import make_model
from blindspot.models.ollama import installed_models, ollama_host, supports_vision
from blindspot.report.build import build_report

from blindspot import challenge
from blindspot.report.leaderboard import build_leaderboard
from blindspot.web_page import CHALLENGE_PAGE, PAGE


MAX_SCENES = 30

# Progress of runs in flight, keyed by a job id chosen by the page, polled via GET /api/progress?job=<id>.
_PROGRESS: dict[str, dict] = {}
_PROGRESS_LOCK = threading.Lock()


def _set_progress(job: str | None, **fields) -> None:
    if not job:
        return
    with _PROGRESS_LOCK:
        _PROGRESS.setdefault(job, {}).update(fields)


def ollama_status() -> dict:
    host = ollama_host()
    try:
        models = installed_models(host)
    except (URLError, TimeoutError, OSError, ValueError):
        return {"available": False, "host": host, "models": [], "vision": []}
    # Vision models first, so the default selection is one that can read images.
    vision = [m for m in models if supports_vision(m, host) is not False]
    return {"available": True, "host": host, "models": vision + [m for m in models if m not in vision],
            "vision": vision}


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


def model_spec_for(provider: str, model_name: str) -> str:
    """Validate a provider/model choice from the page and return a model spec, e.g. 'ollama:qwen2.5vl:7b'."""
    if provider == "ollama":
        if model_name not in ollama_status()["models"]:
            raise ValueError("Choose an installed Ollama model and make sure Ollama is running")
        return f"ollama:{model_name}"
    elif provider == "claude":
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            raise ValueError("Anthropic credentials are missing. Add ANTHROPIC_API_KEY to .env and restart BlindSpot.")
        if not model_name:
            raise ValueError("Enter a Claude model ID.")
        return f"claude:{model_name}"
    elif provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OpenAI credentials are missing. Add OPENAI_API_KEY to .env and restart BlindSpot.")
        if not model_name:
            raise ValueError("Enter an OpenAI model ID.")
        return f"openai:{model_name}"
    elif provider == "gemini":
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise ValueError("Gemini credentials are missing. Add GEMINI_API_KEY to .env and restart BlindSpot.")
        if not model_name:
            raise ValueError("Enter a Gemini model ID.")
        return f"gemini:{model_name}"
    else:
        raise ValueError("Choose Ollama, Claude, OpenAI, or Gemini.")


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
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
        elif self.path == "/challenge":
            self._send(CHALLENGE_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/leaderboard":
            build_leaderboard(Path("runs"), Path("runs") / "leaderboard.html")
            self.send_response(302)
            self.send_header("Location", "/runs/leaderboard.html")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/app.js":
            body = (Path(__file__).with_name("web_ui.js")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            self._json(200, provider_status())
        elif self.path.startswith("/api/progress"):
            job = self.path.partition("job=")[2]
            with _PROGRESS_LOCK:
                state = dict(_PROGRESS.get(job, {}))
            self._json(200, state or {"phase": "waiting"})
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

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        request_origin = f"http://{self.headers.get('Host', '')}"
        if origin and origin.rstrip("/") != request_origin.rstrip("/"):
            self._json(403, {"error": "Requests must come from this local BlindSpot page."})
            return False
        return True

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_POST(self) -> None:
        routes = {"/api/run": self._run, "/api/challenge/new": self._challenge_new,
                  "/api/challenge/answer": self._challenge_answer}
        if self.path not in routes:
            self.send_error(404)
            return
        if self._same_origin():
            routes[self.path]()

    def _challenge_new(self) -> None:
        try:
            self._json(200, challenge.new_challenge(Path("runs"), self._body().get("family")))
        except Exception as exc:
            self._json(400, {"error": str(exc)})

    def _challenge_answer(self) -> None:
        try:
            body = self._body()
            spec = model_spec_for(str(body.get("provider", "ollama")), str(body.get("model", "")).strip())
            options = {"effort": "medium"} if spec.startswith(("claude", "openai")) else {}
            self._json(200, challenge.answer_challenge(str(body.get("id", "")), str(body.get("answer", "")),
                                                       lambda: make_model(spec, **options)))
        except (Exception, SystemExit) as exc:
            self._json(400, {"error": str(exc) or exc.__class__.__name__})

    def _run(self) -> None:
        job = None
        try:
            body = self._body()
            scenes = int(body.get("scenes", 1))
            provider = str(body.get("provider", "ollama"))
            model_name = str(body.get("model", "")).strip()
            seed = body.get("seed")
            seed = random.randrange(1_000_000) if seed in (None, "") else int(seed)
            with_baseline = bool(body.get("baseline", True))
            with_text_only = bool(body.get("text_only", False))
            deeper = bool(body.get("deeper", False))     # two picture styles, reworded questions, where it looked
            job = str(body.get("job", ""))
            job = job if re.fullmatch(r"[A-Za-z0-9-]{1,64}", job) else None
            if not 1 <= scenes <= MAX_SCENES:
                raise ValueError(f"Scenes must be between 1 and {MAX_SCENES}")
            if not 0 <= seed < 2**31:
                raise ValueError("Seed must be a whole number between 0 and 2147483647")
            model_spec = model_spec_for(provider, model_name)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            run_dir = Path("runs") / f"ui-{stamp}"
            families = [f.name for f in list_families()]
            _set_progress(job, phase="Generating and checking pictures", done=0, total=0, correct=0, errors=0)
            generate(GenerateConfig(families=families, n_scenes=scenes, seed=seed, variants=2 if deeper else 1), run_dir)
            # Make the generated scene data immediately reportable, even if a
            # fatal model error interrupts evaluation before any answer is saved.
            report = build_report(run_dir)
            result_path = None
            evaluation_error = None
            try:
                options = {"effort": "medium"} if provider in ("claude", "openai") else {}
                if provider == "claude":
                    options["fallbacks"] = False
                model = make_model(model_spec, **options)

                def track(phase):
                    _set_progress(job, phase=phase, done=0, total=0, correct=0, errors=0)
                    return lambda done, total, correct, errors: _set_progress(
                        job, done=done, total=total, correct=correct, errors=errors)

                result_path = run_eval(run_dir, model, workers=1,
                                       on_progress=track(f"Evaluating {model_spec}"))
                if with_baseline:
                    run_eval(run_dir, make_model("random"), on_progress=track("Scoring the random-guess baseline"))
                if with_text_only:
                    run_eval(run_dir, model, text_only=True, workers=1,
                             on_progress=track("Asking the same questions without the picture"))
                if deeper:
                    for style in (1, 2):
                        run_eval(run_dir, model, style=style, workers=1,
                                 on_progress=track(f"Asking again in other words ({style} of 2)"))
                    run_eval(run_dir, model, grounding=True, workers=1,
                             on_progress=track("Asking where in the picture it looked"))
            except (Exception, SystemExit) as exc:
                evaluation_error = str(exc) or exc.__class__.__name__
            try:
                report = build_report(run_dir)
            except Exception as exc:
                message = f"Report refresh failed: {exc}"
                evaluation_error = (evaluation_error + "; " if evaluation_error else "") + message
            summary = (f"Evaluation results: {result_path.as_posix()}" if result_path
                       else "No evaluation result file was completed.")
            _set_progress(job, phase="Finished")
            self._json(200, {"run_dir": run_dir.as_posix(), "report_url": "/" + report.as_posix(),
                             "summary": summary, "seed": seed, "error": evaluation_error})
        except Exception as exc:
            self._json(400, {"error": str(exc)})
        finally:
            if job:  # forget finished jobs after a while
                timer = threading.Timer(600, lambda: _PROGRESS.pop(job, None))
                timer.daemon = True
                timer.start()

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

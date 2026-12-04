"""Fair prompts, Ollama defaults, family-balanced limits, score ranges, key findings and `compare`.
No network: Ollama and model calls are faked."""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from blindspot.models import FatalModelError, make_model
from blindspot.models import ollama as ollama_mod
from blindspot.models.base import SYSTEM_PROMPT


# ---- one prompt for every provider

def test_every_provider_uses_the_shared_system_prompt():
    import inspect

    from blindspot.models import claude, gemini, openai_model
    for module in (claude, gemini, openai_model):
        assert module.SYSTEM is SYSTEM_PROMPT
    assert "SYSTEM_PROMPT" in inspect.getsource(ollama_mod.OllamaModel.answer)


class _FakeHTTP:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_ollama_sends_shared_prompt_and_flags_truncation(monkeypatch):
    sent = []

    def fake_urlopen(request, timeout=None):
        sent.append(json.loads(request.data))
        return _FakeHTTP({"model": "vis:1", "message": {"content": "ANSWER: 3"}, "done_reason": "stop"})

    monkeypatch.setattr(ollama_mod, "urlopen", fake_urlopen)
    m = ollama_mod.OllamaModel(model="vis:1")
    assert m.answer("q", b"png", {}).text == "ANSWER: 3"
    body = sent[0]
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert body["options"]["num_predict"] == 4096 and "think" not in body
    assert body["messages"][1]["images"]

    monkeypatch.setattr(ollama_mod, "urlopen", lambda r, timeout=None: _FakeHTTP(
        {"model": "vis:1", "message": {"content": "…"}, "done_reason": "length"}))
    from blindspot.models import ModelError
    with pytest.raises(ModelError, match="token limit"):
        m.answer("q", None, {})


def _fake_ollama(monkeypatch, models: dict[str, list[str]] | None):
    """models: name -> capabilities; None = Ollama not running."""
    def fake_get_json(url, payload=None, timeout=5):
        if models is None:
            raise OSError("connection refused")
        if url.endswith("/api/tags"):
            return {"models": [{"name": n} for n in models]}
        return {"capabilities": models[payload["model"]]}
    monkeypatch.setattr(ollama_mod, "_get_json", fake_get_json)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)


def test_ollama_default_is_the_first_installed_vision_model(monkeypatch):
    _fake_ollama(monkeypatch, {"llama3.1:latest": ["completion"], "qwen2.5vl:7b": ["completion", "vision"]})
    m = make_model("ollama")
    assert m.model == "qwen2.5vl:7b" and m.name == "ollama:qwen2.5vl:7b"


def test_ollama_default_explains_missing_vision_model_or_server(monkeypatch):
    _fake_ollama(monkeypatch, {"llama3.1:latest": ["completion"]})
    with pytest.raises(FatalModelError, match="no vision model installed.*llama3.1"):
        make_model("ollama")
    _fake_ollama(monkeypatch, None)
    with pytest.raises(FatalModelError, match="cannot reach Ollama"):
        make_model("ollama")


def test_cli_reports_model_setup_errors_without_a_traceback(monkeypatch, tmp_path):
    from blindspot import cli
    _fake_ollama(monkeypatch, None)
    with pytest.raises(SystemExit, match="ollama: cannot reach Ollama"):
        cli.main(["eval", str(tmp_path), "--model", "ollama"])


# ---- --limit spreads across families

def test_limit_spreads_across_families_and_is_deterministic():
    from blindspot.eval.runner import spread_across_families
    tasks = [{"task_id": f"{fam}-{i}", "family": fam} for fam in ("charts", "gauges", "tables") for i in range(10)]
    picked = spread_across_families(tasks, 7)
    assert Counter(t["family"] for t in picked) == {"charts": 3, "gauges": 2, "tables": 2}
    assert picked == spread_across_families(tasks, 7)
    assert spread_across_families(tasks, 100) == tasks          # everything, original order


# ---- score ranges and key findings

def test_wilson_interval():
    from blindspot.report.build import wilson
    lo, hi = wilson(1, 13)
    assert 0.0 < lo < 0.077 < hi and 0.3 < hi < 0.37
    assert wilson(0, 5)[0] == 0.0 and wilson(5, 5)[1] == 1.0
    assert wilson(0, 0) == (None, None)


def _run(model, overall, fams, skills=None, unanswerable=0, abstained=None, text_only_acc=None):
    from blindspot.report.build import _acc

    def acc(c, n):
        return _acc([{"correct": i < c} for i in range(n)])
    return {"model": model, "text_only": False, "overall": acc(*overall),
            "by_family": {k: acc(*v) for k, v in fams.items()},
            "by_skill": {k: acc(*v) for k, v in (skills or {}).items()},
            "abstention": {"unanswerable_n": unanswerable, "correctly_abstained": abstained},
            "text_only_acc": text_only_acc}


def test_key_findings_name_weakest_family_skill_and_guessing():
    from blindspot.report.build import _key_findings
    runs = {
        "m": _run("qwen", (45, 100), {"gauges": (5, 20), "charts": (15, 20), "tables": (1, 3)},
                  {"reasoning.zone": (1, 13), "counting": (9, 12), "perception.ocr_label": (0, 4)},
                  unanswerable=22, abstained=0.36, text_only_acc=0.23),
        "r": _run("random-baseline", (19, 100), {"gauges": (4, 20)}),
    }
    [finding] = _key_findings(runs)
    assert "45% (36–55%)" in finding and "random guessing: 19%" in finding
    assert "industrial gauges" in finding and "business charts" in finding
    assert "invoices" not in finding                     # 3 questions: too few for a headline
    assert "alarm zones" in finding and "reading text labels" not in finding
    assert "64%" in finding and "need the image" in finding


def test_report_shows_findings_and_ranges(tmp_path):
    from blindspot.core.generate import GenerateConfig, generate
    from blindspot.eval.runner import run_eval
    from blindspot.report.build import build_report

    generate(GenerateConfig(families=["gauges", "charts"], n_scenes=4, seed=3), tmp_path)

    class Half:
        name = "half-model"

        def answer(self, prompt, image, task):
            return SimpleNamespace(text="ANSWER: 0", served_model="half-model", usage={})

    run_eval(tmp_path, Half(), workers=1, log=lambda *a: None)
    run_eval(tmp_path, make_model("random"), log=lambda *a: None)
    page = build_report(tmp_path).read_text()
    assert "Key findings" in page and "half-model" in page
    assert "95% range" in page and 'class="ci"' in page and "Hardest skills" in page


# ---- compare: free models only

def test_compare_runs_only_free_models_on_the_same_tasks(monkeypatch, tmp_path):
    from blindspot import cli
    from blindspot.models import ollama as om

    monkeypatch.setattr(om, "vision_models", lambda host=None: ["vis:1", "vis:2"])
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    calls = []

    def fake_eval(run, model, text_only=False, limit=None, style=0, grounding=False, **o):
        calls.append((model, "text" if text_only else f"style{style}" if style else "ground" if grounding else "", limit))
        if model == "gemini":
            raise SystemExit("gemini: daily free-tier quota used up")
        return run
    monkeypatch.setattr("blindspot.eval.runner.run_eval", fake_eval)
    monkeypatch.setattr("blindspot.models.make_model", lambda spec, **o: spec)
    monkeypatch.setattr("blindspot.report.build.build_report", lambda run: run)

    cli.main(["compare", str(tmp_path / "free"), "-n", "2", "--gemini-limit", "12"])

    assert (tmp_path / "free" / "tasks.jsonl").exists()          # generated on first use
    local = ["", "text", "style1", "style2", "ground"]            # every probe, local models only
    assert calls == ([("random", "", None)]
                     + [("ollama:vis:1", p, None) for p in local] + [("ollama:vis:2", p, None) for p in local]
                     + [("gemini", "", 12)])                      # quota error didn't stop the command
    assert not any(str(m).startswith(("claude", "openai")) for m, *_ in calls)

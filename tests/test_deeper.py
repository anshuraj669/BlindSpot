"""Failure analysis, breaking points, style consistency, export, leaderboard, grounding, reworded prompts,
the receipts family, live challenge and the one-page summary. Offline: models are faked."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from blindspot.core.generate import GenerateConfig, build_scene, generate, load_tasks, render_variant
from blindspot.core.family import get_family
from blindspot.core.scoring import build_prompt, extract_answer, extract_location, grounding_hit
from blindspot.eval.runner import groundable, results_path, run_eval
from blindspot.models import make_model
from blindspot.models.base import Model, ModelResponse

QUIET = dict(log=lambda *a: None)


class Scripted(Model):
    """Answers from a function of the task (and prompt), like a real model would reply."""

    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def answer(self, prompt, image_png, task):
        return ModelResponse(text=self.fn(task, prompt), served_model=self.name)


def oracle_text(task):
    a = task["answer"]
    return "ANSWER: " + ("yes" if a is True else "no" if a is False else str(a))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    generate(GenerateConfig(families=["gauges", "tables", "receipts"], n_scenes=9, seed=11, variants=2), d, **QUIET)
    return d


# ---- 6. grounding: target boxes survive rotation, location parsing

def test_tasks_carry_target_boxes_inside_the_image(run):
    tasks = load_tasks(run)
    boxed = [t for t in tasks if t.get("target_box")]
    assert boxed and {t["family"] for t in boxed} == {"gauges", "tables", "receipts"}
    for t in boxed:
        x0, y0, x1, y1 = t["target_box"]
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    assert any(groundable(t) for t in tasks)


def test_location_parsing_and_hit():
    task = {"target_box": [0.1, 0.4, 0.9, 0.5]}
    assert extract_location("blah\nLOCATION: 50, 45\nANSWER: 3") == (0.5, 0.45)
    assert grounding_hit(task, "LOCATION: 50, 45") is True
    assert grounding_hit(task, "LOCATION: 50, 90") is False
    assert grounding_hit(task, "ANSWER: 3") is None


# ---- 7. reworded prompts

def test_reworded_prompts_ask_the_same_thing():
    task = {"text": "What is the value?", "answer_type": "choice", "choices": ["A", "B"]}
    prompts = [build_prompt(task, style=s) for s in (0, 1, 2)]
    assert len(set(prompts)) == 3
    for p in prompts:
        assert "What is the value?" in p and "A, B" in p and "ANSWER:" in p and "unknown" in p
    assert "LOCATION:" in build_prompt(task, grounding=True)
    assert extract_answer("x\nANSWER: B") == "B"


def test_probe_passes_write_separate_result_files(run):
    model = Scripted("fake", lambda t, p: oracle_text(t) + ("\nLOCATION: 50, 50" if "LOCATION" in p else ""))
    run_eval(run, model, workers=1, **QUIET)
    p1 = run_eval(run, model, style=1, workers=1, **QUIET)
    pg = run_eval(run, model, grounding=True, workers=1, **QUIET)
    assert p1 == results_path(run, "fake", False, 1) and p1.name == "fake__style1.jsonl"
    g = [json.loads(line) for line in pg.read_text().splitlines()]
    assert g and all("looked_right" in r for r in g)
    tasks = {t["task_id"]: t for t in load_tasks(run)}
    assert all(groundable(tasks[r["task_id"]]) for r in g)


# ---- 1. failure analysis

def _rec(task, parsed, correct, abstained=False):
    return {"task": task, "parsed": parsed, "correct": correct, "abstained": abstained, "task_id": "t"}


def test_error_kinds_and_systematic_bias():
    from blindspot.report.analysis import error_kind, failure_analysis
    num = {"answer_type": "number", "answer": 50.0, "tolerance": 1.0, "answerable": True, "domain": [0, 100],
           "family": "gauges", "qtype": "read_value"}
    assert error_kind(_rec(num, "52.5", False)) == "near_miss"
    assert error_kind(_rec(num, "80", False)) == "far_miss"
    assert error_kind(_rec(num, None, False)) == "no_answer"
    assert error_kind(_rec(num, "unknown", False, abstained=True)) == "said_unknown"
    assert error_kind(_rec(dict(num, answer="unknown", answerable=False), "40", False)) == "guessed_hidden"
    recs = [_rec(num, str(50 + d), False) for d in (8, 9, 10, 11, 12, 9)]
    fa = failure_analysis(recs)
    [b] = fa["bias"]
    assert b["mean_error"] > 9 and b["same_direction"] == 1.0 and b["mean_error_pct_of_scale"] > 9


# ---- 2. breaking points

def test_breaking_points_order_levels_and_measure_the_drop():
    from blindspot.report.analysis import breaking_points
    by_axis = {"gauges.rotation=0": {"acc": 0.9, "n": 20}, "gauges.rotation=8": {"acc": 0.6, "n": 20},
               "gauges.rotation=20": {"acc": 0.2, "n": 20}, "gauges.sweep=270": {"acc": 0.5, "n": 20}}
    manifest = {"families": {"gauges": {"axes": {"rotation": [0, 8, 20], "sweep": [270, 180]}}}}
    [bp] = breaking_points(by_axis, manifest, 10)
    assert bp["levels"] == ["0", "8", "20"] and bp["drop"] == pytest.approx(0.7)
    assert bp["from"] == ["0", 0.9] and bp["to"] == ["20", 0.2]


# ---- 3. style consistency, 7. robustness, report sections, 10. summary

def test_report_has_all_new_sections(run):
    from blindspot.report.build import build_report, compute

    # right on picture style 0, wrong on style 1; wrong answers depend on the wording
    def flaky(task, prompt):
        if task["variant"] == 1 and task["answer_type"] in ("number", "integer") and task["answerable"]:
            return f"ANSWER: {float(task['answer']) + 40}\nLOCATION: 1, 1"
        if prompt.startswith("Task:") and task["answer_type"] == "boolean":
            return "ANSWER: maybe"
        return oracle_text(task) + "\nLOCATION: 50, 50"
    model = Scripted("flaky", flaky)
    for extra in ({}, {"style": 1}, {"style": 2}, {"grounding": True}):
        run_eval(run, model, workers=1, **QUIET, **extra)
    run_eval(run, make_model("random"), **QUIET)

    r = compute(Path(run))["runs"]["flaky"]
    assert r["style_flips"]["flipped"] > 0 and r["style_flips"]["examples"]
    assert r["robustness"]["answer_changed"] > 0 and set(r["robustness"]["accuracy_by_wording"]) == {0, 1, 2}
    assert r["grounding"]["n"] > 0
    assert r["failure_analysis"]["kinds"]["far_miss"] > 0
    assert "flaky__style1" not in compute(Path(run))["runs"]       # probes are attached, not separate models

    page = build_report(run).read_text()
    for heading in ("Where it breaks", "Why it was wrong", "Same picture, different style",
                    "Does the wording matter?", "Did it look in the right place?", "summary.html"):
        assert heading in page
    summary = (Path(run) / "report" / "summary.html").read_text()
    assert "Key findings" in summary and "Save as PDF" in summary


# ---- 4. export

def test_export_makes_new_verified_tasks_of_the_failed_kinds(run, tmp_path):
    from blindspot.export import export_failures

    def bad_at_lookups(task, prompt):
        return "ANSWER: 0" if task["qtype"] in ("lookup_qty", "read_tax") else oracle_text(task)
    run_eval(run, Scripted("lookup-fail", bad_at_lookups), workers=1, **QUIET)
    out = tmp_path / "train"
    summary = export_failures(run, "lookup-fail", out, n=12, **QUIET)

    tasks = load_tasks(out)
    assert {t["qtype"] for t in tasks} <= {"lookup_qty", "read_tax"} and tasks
    assert summary["examples"] == len(tasks)
    old = {t["image_sha"] for t in load_tasks(run)}
    assert not old & {t["image_sha"] for t in tasks}                # new pictures, no overlap with the test
    ex = json.loads((out / "train.jsonl").read_text().splitlines()[0])
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"] and ex["messages"][2]["content"].startswith("ANSWER: ")
    assert (out / ex["messages"][1]["content"][0]["image"]).exists()
    with pytest.raises(SystemExit, match="no results"):
        export_failures(run, "nobody", tmp_path / "x", **QUIET)


# ---- 5. leaderboard

def test_leaderboard_ranks_models_across_runs(run, tmp_path):
    import shutil

    from blindspot.report.leaderboard import build_leaderboard, collect
    root = tmp_path / "runs"
    root.mkdir()
    shutil.copytree(run, root / "a")
    data = collect(root)
    assert "random-baseline" in data["models"] and "flaky" in data["models"]
    page = build_leaderboard(root).read_text()
    assert page.index("flaky") < page.index("random-baseline")        # better model ranked first
    assert "a/report/index.html" in page


# ---- 8. receipts family

def test_receipt_verifier_catches_wrong_stamp_and_uncovered_stain():
    fam = get_family("receipts")
    diff = dict(fam.default_difficulty(), damage="stain")
    scene, _ = build_scene(fam, 7, diff)
    rr, _ = render_variant(fam, scene, 7, 0, diff)
    assert all(c.passed for c in fam.verify(scene, rr))
    flipped = copy.deepcopy(scene)
    flipped["paid"] = not scene["paid"]
    assert any(c.name == "stamp_matches_scene" and not c.passed for c in fam.verify(flipped, rr))
    clean = copy.deepcopy(scene)
    clean["stained"] = False
    rr_clean, _ = render_variant(fam, clean, 7, 0, diff)
    assert any(c.name == "stain_hides_total" and not c.passed for c in fam.verify(scene, rr_clean))


def test_stained_receipt_total_is_unknown(run):
    for t in load_tasks(run):
        if t["family"] == "receipts" and t["qtype"] == "read_total" and t["difficulty"]["damage"] == "stain":
            assert t["answer"] == "unknown" and "abstention" in t["skills"]


# ---- 9. live challenge

def test_challenge_round_trip(tmp_path, monkeypatch):
    from blindspot import challenge
    c = challenge.new_challenge(tmp_path, family="tables")
    assert c["image_url"].startswith(f"/runs/challenge/{c['id']}/") and c["question"]
    run_dir, task = challenge._CHALLENGES[c["id"]]
    assert (run_dir / task["image"]).exists()

    right = challenge._display(task["answer"])
    result = challenge.answer_challenge(c["id"], right, lambda: Scripted("m", lambda t, p: "ANSWER: nonsense"))
    assert result["human"]["correct"] is True and result["model"]["correct"] is False
    assert result["model"]["name"] == "m" and result["correct_answer"] == right
    with pytest.raises(ValueError, match="expired"):
        challenge.answer_challenge("missing", "1", lambda: None)


def test_challenge_routes(monkeypatch, tmp_path):
    from blindspot import web
    from test_web_ui import invoke_ui
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(web, "ollama_status", lambda: {"available": True, "host": "x", "models": ["vis:1"],
                                                       "vision": ["vis:1"]})
    monkeypatch.setattr(web, "make_model", lambda spec, **o: Scripted(spec, lambda t, p: oracle_text(t)))
    status, body = invoke_ui("POST", "/api/challenge/new", {})
    c = json.loads(body)
    assert status == 200 and c["id"]
    status, body = invoke_ui("POST", "/api/challenge/answer", {"id": c["id"], "answer": "zzz",
                                                                "provider": "ollama", "model": "vis:1"})
    r = json.loads(body)
    assert status == 200 and r["model"]["correct"] is True and r["model"]["name"] == "ollama:vis:1"
    status, _ = invoke_ui("GET", "/challenge")
    assert status == 200


# ---- CLI wiring

def test_cli_eval_probe_flags_and_report_pdf_flag(tmp_path, monkeypatch):
    from blindspot import cli
    generate(GenerateConfig(families=["tables"], n_scenes=2, seed=3), tmp_path, **QUIET)
    cli.main(["eval", str(tmp_path), "--model", "oracle", "--robustness", "--grounding", "--no-report"])
    names = {p.name for p in (tmp_path / "results").glob("*.jsonl")}
    assert names == {"oracle.jsonl", "oracle__style1.jsonl", "oracle__style2.jsonl", "oracle__grounding.jsonl"}
    monkeypatch.setattr("blindspot.report.build.export_pdf", lambda p: None)
    cli.main(["report", str(tmp_path), "--pdf"])
    assert (tmp_path / "report" / "summary.html").exists()


def test_task_browser_groups_questions_by_picture(run):
    from blindspot.report.build import build_report
    build_report(run)
    page = (Path(run) / "report" / "tasks.html").read_text()
    tasks = load_tasks(run)
    assert page.count('class="tile picture"') == len({t["image"] for t in tasks})
    assert page.count("<li class=q ") == len(tasks)
    assert "random-baseline</b>" in page and "__text-only" not in page.split("<script>")[0].split("<h2>")[-1]


def test_robustness_separates_changed_answers_from_lost_format():
    from blindspot.report.analysis import robustness
    num = {"answer_type": "number", "answer": 57.0}
    rec = lambda parsed, ok=False: {"task": num, "parsed": parsed, "correct": ok}  # noqa: E731
    base = {"a": rec("57", True), "b": rec("10"), "c": rec("12")}
    styles = {1: {"a": rec("57.0", True), "b": rec("11"), "c": rec("12")},
              2: {"a": rec("57", True), "b": rec("10"), "c": rec(None)}}
    r = robustness(base, styles)
    assert r["compared"] == 2 and r["answer_changed"] == 0.5     # 57 == 57.0; 10 vs 11 changed
    assert r["format_lost"] == pytest.approx(1 / 3, abs=1e-3)    # c: one wording gave no answer


def test_breaking_chart_keeps_every_level_and_one_colour_per_model():
    from blindspot.report.build import _breaking_section
    pt = lambda acc, n: {"acc": acc, "n": n, "correct": round(acc * n), "lo": acc - .1, "hi": acc + .1}  # noqa: E731
    small = {"model": "small", "breaking_points": [{"family": "tables", "axis": "degradation", "levels": ["none", "low"],
                                                    "points": [pt(1, 1), pt(1, 1)], "drop": None}]}
    big = {"model": "big", "breaking_points": [{"family": "tables", "axis": "degradation",
                                                "levels": ["none", "low", "high"],
                                                "points": [pt(.8, 12), pt(.8, 12), pt(.5, 12)], "drop": .3}]}
    html = _breaking_section({"s": small, "b": big})
    assert ">high<" in html                           # the level only the bigger model has is not dropped
    assert "small:" not in html                       # 1 question per level: no line drawn for it

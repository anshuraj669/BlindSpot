import copy
import json
import random

import pytest

from blindspot.core.family import get_family, list_families
from blindspot.core.generate import GenerateConfig, build_scene, derive_seed, generate, render_variant
from blindspot.core.scoring import build_prompt, extract_answer, score
from blindspot.core.types import UNKNOWN, Question
from blindspot.core.validate import check_question, image_hash
from blindspot.eval.runner import load_results, run_eval
from blindspot.models import make_model

FAMILIES = [f.name for f in list_families()]


def _scene(name, i, **fixed):
    fam = get_family(name)
    seed = derive_seed(123, name, i)
    diff = fam.sample_difficulty(random.Random(seed))
    diff.update(fixed)
    scene, qs = build_scene(fam, seed, diff)
    return fam, seed, diff, scene, qs


@pytest.mark.parametrize("name", FAMILIES)
def test_same_seed_same_image(name):
    fam, seed, diff, scene, _ = _scene(name, 1)
    _, a = render_variant(fam, scene, seed, 0, diff)
    _, b = render_variant(fam, copy.deepcopy(scene), seed, 0, diff)
    assert image_hash(a) == image_hash(b)


@pytest.mark.parametrize("name", FAMILIES)
def test_generated_questions_pass_validation_and_verification(name):
    for i in range(25):
        fam, seed, diff, scene, qs = _scene(name, i)
        assert qs
        for q in qs:
            failed = [c for c in check_question(q) if not c.passed]
            assert not failed, (q.text, failed)
        rr, _ = render_variant(fam, scene, seed, 0, diff)
        failed = [c for c in fam.verify(scene, rr) if not c.passed]
        assert not failed, failed


def test_gauge_verifier_catches_wrong_ground_truth():
    fam, seed, diff, scene, _ = _scene("gauges", 4, occlusion="none")
    rr, _ = render_variant(fam, scene, seed, 0, diff)
    wrong = copy.deepcopy(scene)
    g = wrong["gauges"][0]
    g["value"] = g["value"] + 2 * g["minor_step"] if g["value"] < g["max"] - 3 * g["minor_step"] \
        else g["value"] - 2 * g["minor_step"]
    checks = fam.verify(wrong, rr)
    assert any(not c.passed for c in checks), "verifier accepted a needle at the wrong value"


def test_chart_verifier_catches_wrong_ground_truth():
    fam, seed, diff, scene, _ = _scene("charts", 2)
    rr, _ = render_variant(fam, scene, seed, 0, diff)
    wrong = copy.deepcopy(scene)
    wrong["values"][0] += scene["grid_step"]
    rr_meta_wrong = copy.deepcopy(rr)
    rr_meta_wrong.meta["items"][0]["value"] = wrong["values"][0]
    assert any(not c.passed for c in fam.verify(wrong, rr_meta_wrong))


def test_occluded_gauge_is_unanswerable_and_hidden():
    fam, seed, diff, scene, qs = _scene("gauges", 5, occlusion="one", n_gauges=1)
    assert all(q.answer == UNKNOWN for q in qs)
    rr, _ = render_variant(fam, scene, seed, 0, diff)
    hidden = [c for c in fam.verify(scene, rr) if c.name.endswith("needle_hidden")]
    assert hidden and all(c.passed for c in hidden)


def test_ambiguous_question_rejected():
    q = Question(qtype="argmax", text="?", answer="A", answer_type="choice", choices=["A", "B"],
                 skills=[], margin=0.1, min_margin=0.5)
    assert any(c.name == "unambiguous_margin" and not c.passed for c in check_question(q))


@pytest.mark.parametrize("raw,task,correct", [
    ("blah\nANSWER: 42.5", {"answer": 42, "answer_type": "number", "tolerance": 0.5}, True),
    ("ANSWER: 43.1 psi", {"answer": 42, "answer_type": "number", "tolerance": 0.5}, False),
    ("ANSWER: 1,250", {"answer": 1250, "answer_type": "number", "tolerance": 1}, True),
    ("ANSWER: Yes.", {"answer": True, "answer_type": "boolean"}, True),
    ("ANSWER: no", {"answer": True, "answer_type": "boolean"}, False),
    ("ANSWER: **Plant C**", {"answer": "Plant C", "answer_type": "choice", "choices": ["Plant B", "Plant C"]}, True),
    ("ANSWER: unknown", {"answer": UNKNOWN, "answer_type": "number", "tolerance": 1}, True),
    ("ANSWER: unknown", {"answer": 5, "answer_type": "number", "tolerance": 1}, False),
    ("ANSWER: 7", {"answer": UNKNOWN, "answer_type": "number", "tolerance": 1}, False),
    ("I think it's 3", {"answer": 3, "answer_type": "integer"}, False),
])
def test_scoring(raw, task, correct):
    assert score(task, raw)["correct"] is correct


def test_prompt_mentions_format():
    t = {"text": "Which?", "answer_type": "choice", "choices": ["A", "B"]}
    p = build_prompt(t)
    assert "A, B" in p and "ANSWER:" in p and "unknown" in p
    assert "unknown" not in build_prompt(t, text_only=True)
    assert extract_answer("x\nANSWER: a\nANSWER: b") == "b"


def test_end_to_end_oracle_and_random(tmp_path):
    m = generate(GenerateConfig(families=FAMILIES, n_scenes=6, seed=9, variants=2), tmp_path, log=lambda *a: None)
    assert m["counts"]["tasks"] > 0 and m["counts"]["rejections"] == 0
    oracle = load_results(run_eval(tmp_path, make_model("oracle"), log=lambda *a: None))
    assert all(r["correct"] for r in oracle.values())
    rnd = load_results(run_eval(tmp_path, make_model("random"), log=lambda *a: None))
    assert sum(r["correct"] for r in rnd.values()) < 0.6 * len(rnd)
    tasks = [json.loads(line) for line in open(tmp_path / "tasks.jsonl")]
    assert {t["variant"] for t in tasks} == {0, 1}

    from blindspot.report.build import build_report
    assert build_report(tmp_path).exists()


# ---- verifiers of the newer families must reject a scene whose data disagrees with the pixels

def test_table_verifier_catches_wrong_redaction():
    fam, seed, diff, scene, _ = _scene("tables", 3, redaction="none")
    rr, _ = render_variant(fam, scene, seed, 0, diff)
    wrong = copy.deepcopy(scene)
    wrong["redacted_row"] = 0
    assert any(not c.passed for c in fam.verify(wrong, rr))


def test_redacted_table_is_unanswerable_where_hidden():
    fam, seed, diff, scene, qs = _scene("tables", 6, redaction="one")
    by = {q.qtype: q for q in qs}
    assert by["sum_totals"].answer == UNKNOWN and by["argmax_total"].answer == UNKNOWN
    assert by["lookup_qty"].answer != UNKNOWN  # quantities stay visible


def test_shelf_verifier_catches_wrong_product():
    fam, seed, diff, scene, _ = _scene("shelves", 2, occlusion="none")
    rr, _ = render_variant(fam, scene, seed, 0, diff)
    wrong = copy.deepcopy(scene)
    row = wrong["shelves"][0]
    j = next(i for i, x in enumerate(row) if x is not None)
    row[j] = None
    assert any(not c.passed for c in fam.verify(wrong, rr))


def test_gridmap_verifier_catches_wrong_cell():
    fam, seed, diff, scene, _ = _scene("gridmaps", 2)
    rr, _ = render_variant(fam, scene, seed, 0, diff)
    wrong = copy.deepcopy(scene)
    special = {tuple(wrong["robot"])} | {tuple(d) for d in wrong["docks"]}
    r, c = next((r, c) for r in range(len(wrong["grid"])) for c in range(len(wrong["grid"]))
                if (r, c) not in special)
    wrong["grid"][r][c] ^= 1
    assert any(not c.passed for c in fam.verify(wrong, rr))


def test_diagram_verifier_catches_missing_link_and_flipped_arrow():
    fam, seed, diff, scene, _ = _scene("diagrams", 2, edges="directed")
    rr, _ = render_variant(fam, scene, seed, 0, diff)
    dropped = copy.deepcopy(scene)
    dropped["edges"].pop(0)
    assert any(c.name == "cv_no_phantom_links" and not c.passed for c in fam.verify(dropped, rr))
    flipped = copy.deepcopy(scene)
    flipped["edges"][0] = flipped["edges"][0][::-1]
    assert any(c.name == "cv_arrow_directions" and not c.passed for c in fam.verify(flipped, rr))


# ---- OpenAI adapter, exercised against a mocked HTTP endpoint (no network, no key)

def _openai_with_fake_server(handler):
    import httpx2 as httpx
    import openai

    from blindspot.models.openai_model import OpenAIModel

    m = OpenAIModel(model="gpt-5.5")
    m._client = openai.OpenAI(api_key="test", max_retries=0,
                              http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return m


def _fake_response(text, model="gpt-5.5-2026-04-23", status="completed", content_type="output_text"):
    part = {"type": content_type, "text": text, "annotations": []} if content_type == "output_text" \
        else {"type": "refusal", "refusal": text}
    return {"id": "resp_1", "object": "response", "created_at": 0, "model": model, "status": status,
            "output": [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                        "content": [part]}],
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}}


def test_openai_adapter_sends_image_and_parses_answer():
    import httpx2 as httpx

    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_fake_response("The needle is at 42.\nANSWER: 42"))

    m = _openai_with_fake_server(handler)
    r = m.answer("What is the reading?", b"\x89PNG fake", {})
    content = seen["body"]["input"][0]["content"]
    assert content[0]["type"] == "input_image" and content[0]["image_url"].startswith("data:image/png;base64,")
    assert content[1] == {"type": "input_text", "text": "What is the reading?"}
    assert seen["body"]["reasoning"] == {"effort": "medium"}
    assert extract_answer(r.text) == "42"
    assert r.served_model == "gpt-5.5"  # dated snapshot of the requested model is not a fallback
    assert r.usage == {"input_tokens": 10, "output_tokens": 5}


def test_openai_adapter_errors():
    import httpx2 as httpx

    from blindspot.models import FatalModelError, ModelError

    refusing = _openai_with_fake_server(lambda req: httpx.Response(200, json=_fake_response("no", content_type="refusal")))
    with pytest.raises(ModelError, match="refusal"):
        refusing.answer("q", None, {})
    bad_key = _openai_with_fake_server(lambda req: httpx.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(FatalModelError):
        bad_key.answer("q", None, {})


def test_openai_adapter_without_key(monkeypatch):
    from blindspot.models import FatalModelError
    from blindspot.models.openai_model import OpenAIModel

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(FatalModelError, match="OPENAI_API_KEY"):
        OpenAIModel().answer("q", None, {})


@pytest.mark.parametrize("name,qtype,tol", [("diagrams", "adjacent", 0), ("gridmaps", "cell_is_rack", 0),
                                            ("tables", "compare_totals", 0),
                                            # shelves flips the target when only one answer is possible
                                            ("shelves", "product_present", 2)])
def test_boolean_answers_are_stratified(name, qtype, tol):
    """With a balance key, consecutive scene pairs get opposite answers: an exact 50/50 split."""
    fam = get_family(name)
    answers, by_parity = [], {0: 0, 1: 0}
    for slot in range(40):
        seed = derive_seed(7, name, slot)
        diff = fam.sample_difficulty(random.Random(seed))
        _, qs = build_scene(fam, seed, diff, balance_key=(7, name, slot))
        a = [q.answer for q in qs if q.qtype == qtype]
        if a:
            answers.append(a[0])
            by_parity[slot % 2] += a[0] is True
    assert len(answers) == 40
    assert abs(answers.count(True) - 20) <= tol
    # The answer must not simply follow slot parity (that would align with sweep levels).
    assert 0 < by_parity[0] < 20

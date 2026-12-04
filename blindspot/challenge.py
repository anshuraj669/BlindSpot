"""Live challenge: a person and a model answer the same freshly generated question.

The page asks for a new challenge (one new scene from a random picture type), the person answers,
then the model answers the same question with the same prompt as in an evaluation, and both are
scored against the reference answer computed from the scene data.
"""

from __future__ import annotations

import random
import threading
import time
from datetime import datetime
from pathlib import Path

from blindspot.core.draw import fmt_num
from blindspot.core.family import list_families
from blindspot.core.generate import GenerateConfig, generate, load_tasks
from blindspot.core.scoring import build_prompt, format_hint, score
from blindspot.core.types import UNKNOWN
from blindspot.models import ModelError

_CHALLENGES: dict[str, tuple[Path, dict]] = {}
_LOCK = threading.Lock()
FAMILY_TITLES = {"gauges": "Industrial gauges", "charts": "Business charts", "tables": "Invoices and tables",
                 "shelves": "Shop shelves", "gridmaps": "Warehouse maps", "diagrams": "Network diagrams",
                 "receipts": "Scanned receipts"}


def _display(answer) -> str:
    if isinstance(answer, bool):
        return "yes" if answer else "no"
    return fmt_num(answer) if isinstance(answer, (int, float)) else str(answer)


def new_challenge(root: Path, family: str | None = None, rng: random.Random | None = None) -> dict:
    rng = rng or random.Random()
    names = [f.name for f in list_families()]
    if family and family not in names:
        raise ValueError(f"unknown picture type {family!r}")
    family = family or rng.choice(names)
    cid = datetime.now().strftime("%Y%m%d-%H%M%S-") + f"{rng.randrange(16**6):06x}"
    run_dir = root / "challenge" / cid
    generate(GenerateConfig(families=[family], n_scenes=1, seed=rng.randrange(2**31)), run_dir, log=lambda *a: None)
    tasks = load_tasks(run_dir)
    if not tasks:
        raise RuntimeError("the generated picture failed its checks; try again")
    answerable = [t for t in tasks if t["answerable"]]
    # mostly answerable questions; sometimes one whose answer is hidden, to test honesty
    task = rng.choice(answerable if answerable and rng.random() < 0.85 else tasks)
    with _LOCK:
        _CHALLENGES[cid] = (run_dir, task)
    return {"id": cid, "image_url": f"/runs/challenge/{cid}/{task['image']}", "question": task["text"],
            "answer_type": task["answer_type"], "choices": task.get("choices"), "hint": format_hint(task),
            "family": FAMILY_TITLES.get(family, family)}


def answer_challenge(cid: str, human_answer: str, make_model) -> dict:
    with _LOCK:
        found = _CHALLENGES.get(cid)
    if not found:
        raise ValueError("this challenge has expired; start a new one")
    run_dir, task = found
    human = score(task, f"ANSWER: {human_answer.strip() or 'none'}")
    result = {"correct_answer": _display(task["answer"]),
              "tolerance": task["tolerance"] if task["answer_type"] == "number" and task["answer"] != UNKNOWN else None,
              "human": {"answer": human_answer, "correct": bool(human["correct"])}}
    t0 = time.time()
    try:
        model = make_model()
        resp = model.answer(build_prompt(task), (run_dir / task["image"]).read_bytes(), task)
        s = score(task, resp.text)
        result["model"] = {"name": model.name, "answer": s["parsed"], "correct": bool(s["correct"]),
                           "seconds": round(time.time() - t0, 1), "reply": (resp.text or "")[-600:]}
    except ModelError as exc:
        result["model"] = {"error": str(exc)}
    return result

"""Run a model over a generated task set and score every answer.

Results go to <run>/results/<model>[__text-only].jsonl, one line per task,
appended as they finish, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from blindspot.core.generate import load_tasks
from blindspot.core.scoring import build_prompt, extract_location, grounding_hit, score
from blindspot.models import FatalModelError, Model, ModelError


def results_path(run_dir: Path, model_name: str, text_only: bool, style: int = 0, grounding: bool = False) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._@-]+", "_", model_name)
    probe = ("__text-only" if text_only else "") + (f"__style{style}" if style else "") + \
            ("__grounding" if grounding else "")
    return run_dir / "results" / f"{slug}{probe}.jsonl"


# Tasks used by the grounding probe: they name one place, and that place is a small part of the image
# (pointing "somewhere in the image" at a single big gauge proves nothing).
MAX_TARGET_AREA = 0.45


def groundable(task: dict) -> bool:
    b = task.get("target_box")
    return bool(b) and task.get("answerable", True) and (b[2] - b[0]) * (b[3] - b[1]) <= MAX_TARGET_AREA


def load_results(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["task_id"]] = r
    return out


def spread_across_families(tasks: list[dict], limit: int) -> list[dict]:
    """Take `limit` tasks round-robin across families (tasks.jsonl is grouped by family, so a plain
    slice would test only the first family), in a fixed shuffled order within each family so the
    sample covers different scenes and question types. Deterministic: resumed runs and different
    models get the same tasks."""
    by_family: dict[str, list[dict]] = {}
    for t in tasks:
        by_family.setdefault(t["family"], []).append(t)
    queues = [random.Random(f"blindspot-{fam}").sample(ts, len(ts)) for fam, ts in by_family.items()]
    picked, i = [], 0
    while len(picked) < limit and any(queues):
        q = queues[i % len(queues)]
        if q:
            picked.append(q.pop(0))
        i += 1
    order = {t["task_id"]: n for n, t in enumerate(tasks)}
    return sorted(picked, key=lambda t: order[t["task_id"]])


def run_eval(run_dir: str | Path, model: Model, text_only: bool = False, limit: int | None = None,
             families: list[str] | None = None, workers: int = 4, retry_errors: bool = True, log=print,
             on_progress=None, style: int = 0, grounding: bool = False) -> Path:
    """on_progress(done, total, correct, errors) is called after each task (used by the web UI).
    style: reworded prompt (robustness probe); grounding: also ask where the model looked."""
    run_dir = Path(run_dir)
    tasks = load_tasks(run_dir)
    if families:
        tasks = [t for t in tasks if t["family"] in families]
    if text_only or style:
        # Text is identical across style variants; probe each question once.
        tasks = [t for t in tasks if t["variant"] == 0]
    if grounding:
        tasks = [t for t in tasks if groundable(t)]
    if limit:
        tasks = spread_across_families(tasks, limit)

    path = results_path(run_dir, model.name, text_only, style, grounding)
    path.parent.mkdir(exist_ok=True)
    done = load_results(path)
    todo = [t for t in tasks if t["task_id"] not in done or (retry_errors and done[t["task_id"]].get("error"))]
    probe = " (text-only)" if text_only else f" (reworded prompt {style})" if style else ""
    probe += " (grounding)" if grounding else ""
    log(f"{model.name}{probe}: {len(tasks)} tasks, {len(tasks) - len(todo)} already done")

    lock = threading.Lock()
    stats = {"n": 0, "correct": 0, "errors": 0}

    def one(task):
        prompt = build_prompt(task, text_only=text_only, style=style, grounding=grounding)
        image = None if text_only else (run_dir / task["image"]).read_bytes()
        rec = {"task_id": task["task_id"], "model": model.name, "text_only": text_only}
        if style:
            rec["prompt_style"] = style
        t0 = time.time()
        try:
            resp = model.answer(prompt, image, task)
            rec.update(raw=resp.text, served_model=resp.served_model, usage=resp.usage, error=None)
            rec.update(score(task, resp.text))
            if grounding:
                loc = extract_location(resp.text)
                rec.update(location=list(loc) if loc else None, looked_right=grounding_hit(task, resp.text))
        except FatalModelError:
            raise
        except ModelError as e:
            rec.update(raw=None, error=str(e), correct=None)
        rec["latency_s"] = round(time.time() - t0, 2)
        return rec

    with open(path, "a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, t) for t in todo]
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except FatalModelError as e:
                pool.shutdown(wait=True, cancel_futures=True)
                raise SystemExit(f"{model.name}: {e}") from None
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                stats["n"] += 1
                stats["errors"] += bool(rec.get("error"))
                stats["correct"] += bool(rec.get("correct"))
                if on_progress:
                    on_progress(stats["n"], len(todo), stats["correct"], stats["errors"])
                if stats["n"] % 20 == 0 or stats["n"] == len(todo):
                    scored = stats["n"] - stats["errors"]
                    acc = stats["correct"] / scored if scored else 0
                    log(f"  {stats['n']}/{len(todo)}  acc so far {acc:.1%}  errors {stats['errors']}")
    return path

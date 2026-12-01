"""Run a model over a generated task set and score every answer.

Results go to <run>/results/<model>[__text-only].jsonl, one line per task,
appended as they finish, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from blindspot.core.generate import load_tasks
from blindspot.core.scoring import build_prompt, score
from blindspot.models import FatalModelError, Model, ModelError


def results_path(run_dir: Path, model_name: str, text_only: bool) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._@-]+", "_", model_name)
    return run_dir / "results" / f"{slug}{'__text-only' if text_only else ''}.jsonl"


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


def run_eval(run_dir: str | Path, model: Model, text_only: bool = False, limit: int | None = None,
             families: list[str] | None = None, workers: int = 4, retry_errors: bool = True, log=print) -> Path:
    run_dir = Path(run_dir)
    tasks = load_tasks(run_dir)
    if families:
        tasks = [t for t in tasks if t["family"] in families]
    if text_only:
        # Text is identical across style variants; probe each question once.
        tasks = [t for t in tasks if t["variant"] == 0]
    if limit:
        tasks = tasks[:limit]

    path = results_path(run_dir, model.name, text_only)
    path.parent.mkdir(exist_ok=True)
    done = load_results(path)
    todo = [t for t in tasks if t["task_id"] not in done or (retry_errors and done[t["task_id"]].get("error"))]
    log(f"{model.name}{' (text-only)' if text_only else ''}: {len(tasks)} tasks, {len(tasks) - len(todo)} already done")

    lock = threading.Lock()
    stats = {"n": 0, "correct": 0, "errors": 0}

    def one(task):
        prompt = build_prompt(task, text_only=text_only)
        image = None if text_only else (run_dir / task["image"]).read_bytes()
        rec = {"task_id": task["task_id"], "model": model.name, "text_only": text_only}
        t0 = time.time()
        try:
            resp = model.answer(prompt, image, task)
            rec.update(raw=resp.text, served_model=resp.served_model, usage=resp.usage, error=None)
            rec.update(score(task, resp.text))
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
                if stats["n"] % 20 == 0 or stats["n"] == len(todo):
                    scored = stats["n"] - stats["errors"]
                    acc = stats["correct"] / scored if scored else 0
                    log(f"  {stats['n']}/{len(todo)}  acc so far {acc:.1%}  errors {stats['errors']}")
    return path

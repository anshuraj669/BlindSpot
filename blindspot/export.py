"""Turn a model's failures into new, verified training data.

    blindspot export runs/real --model ollama:qwen2.5vl:7b -n 300 --out runs/qwen-train

1. Read which picture types, question types and difficulty settings the model got wrong.
2. Generate NEW scenes (new seed, so no overlap with the test) with those same settings,
   keeping only the question types it failed, in proportion to how often it failed them.
3. Every scene passes the usual checks (answers computed from data, pixel verification).

The output folder is a normal BlindSpot task set (evaluate it with `blindspot eval`) plus
train.jsonl: one chat-format example per question (system prompt, image + question, answer),
ready for vision fine-tuning.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from blindspot.core.draw import fmt_num
from blindspot.core.generate import GenerateConfig, derive_seed, generate, load_tasks
from blindspot.core.scoring import build_prompt
from blindspot.core.types import UNKNOWN
from blindspot.eval.runner import load_results
from blindspot.models.base import SYSTEM_PROMPT


def find_results(run_dir: Path, model: str) -> Path:
    """The main results file of `model` in a run (by model name or file name)."""
    candidates = []
    for path in sorted((run_dir / "results").glob("*.jsonl")):
        if any(path.stem.endswith(s) for s in ("__text-only", "__style1", "__style2", "__grounding")):
            continue
        first = next((json.loads(line) for line in path.open() if line.strip()), None)
        if first and model in (first.get("model"), path.stem):
            return path
        if first:
            candidates.append(first.get("model"))
    raise SystemExit(f"no results for {model!r} in {run_dir}; models with results: {', '.join(candidates) or 'none'}")


def failure_profile(run_dir: Path, model: str) -> dict:
    """{family: {"qtypes": Counter, "difficulties": [difficulty dicts of failed tasks]}}"""
    tasks = {t["task_id"]: t for t in load_tasks(run_dir)}
    recs = load_results(find_results(run_dir, model))
    profile: dict[str, dict] = defaultdict(lambda: {"qtypes": Counter(), "difficulties": []})
    for r in recs.values():
        t = tasks.get(r["task_id"])
        if t is None or r.get("error") or r.get("correct"):
            continue
        p = profile[t["family"]]
        p["qtypes"][t["qtype"]] += 1
        p["difficulties"].append(t["difficulty"])
    return dict(profile)


def answer_text(task: dict) -> str:
    a = task["answer"]
    if a == UNKNOWN:
        return "ANSWER: unknown"
    if task["answer_type"] == "boolean":
        return f"ANSWER: {'yes' if a else 'no'}"
    if task["answer_type"] in ("number", "integer"):
        return f"ANSWER: {fmt_num(a)}"
    return f"ANSWER: {a}"


def export_failures(run_dir: str | Path, model: str, out_dir: str | Path, n: int = 200, seed: int | None = None,
                    log=print) -> dict:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    if (out_dir / "tasks.jsonl").exists():
        raise SystemExit(f"{out_dir} already contains a task set; choose a new --out")
    profile = failure_profile(run_dir, model)
    if not profile:
        raise SystemExit(f"{model} made no mistakes in {run_dir}: nothing to export")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    seed = seed if seed is not None else derive_seed(manifest["config"]["seed"], "export") % 2**31

    total = sum(sum(p["qtypes"].values()) for p in profile.values())
    rng = random.Random(seed)
    plan = []
    for fam, p in sorted(profile.items()):
        quota = max(1, round(n * sum(p["qtypes"].values()) / total))     # examples, in proportion to failures
        per_scene = max(1, len(p["qtypes"]))                               # failing question types per scene
        plan += [(fam, rng.choice(p["difficulties"])) for _ in range(math.ceil(quota / per_scene))]
    rng.shuffle(plan)
    keep = {fam: set(p["qtypes"]) for fam, p in profile.items()}
    log(f"{model} failed {total} tasks in {len(profile)} picture types; generating {len(plan)} new scenes")
    generate(GenerateConfig(families=sorted(profile), n_scenes=len(plan), seed=seed, plan=plan, keep_qtypes=keep),
             out_dir, log=log)

    examples = 0
    with open(out_dir / "train.jsonl", "w") as f:
        for t in load_tasks(out_dir):
            f.write(json.dumps({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image", "image": t["image"]},
                                                 {"type": "text", "text": build_prompt(t)}]},
                    {"role": "assistant", "content": answer_text(t)},
                ],
                "metadata": {"task_id": t["task_id"], "family": t["family"], "qtype": t["qtype"],
                             "skills": t["skills"], "difficulty": t["difficulty"], "answer": t["answer"],
                             "tolerance": t["tolerance"], "source_run": str(run_dir), "source_model": model},
            }) + "\n")
            examples += 1
    summary = {"model": model, "source_run": str(run_dir), "seed": seed, "examples": examples,
               "failures_by_family": {k: dict(v["qtypes"]) for k, v in profile.items()}}
    (out_dir / "export.json").write_text(json.dumps(summary, indent=2))
    log(f"{examples} training examples -> {out_dir / 'train.jsonl'} (images under {out_dir / 'scenes'})")
    return summary

"""The generic generation pipeline.

  seed -> scene data (ground truth) -> questions + answers (from data)
       -> render -> degrade -> validate -> task package on disk

Output layout:
  <out>/manifest.json          run config, generator versions, validation summary
  <out>/tasks.jsonl            one line per accepted task
  <out>/rejected.jsonl         scenes/questions that failed validation, with reasons
  <out>/scenes/<scene_id>/     scene.json (ground truth), v<k>.png, validation.json
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from blindspot import __version__

from . import augment
from .family import Family, get_family
from .types import Check
from .validate import check_image, check_question, dataset_checks, image_hash


def derive_seed(*parts) -> int:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big")


@dataclass
class GenerateConfig:
    families: list[str]
    n_scenes: int
    seed: int = 0
    variants: int = 1                     # renders per scene with different styles
    overrides: dict = field(default_factory=dict)   # fix difficulty axes, e.g. {"rotation": 0}
    sweep: str | None = None              # vary one axis evenly, hold others easiest
    # Targeted generation (used by `blindspot export`): an explicit list of (family, difficulty) scenes,
    # keeping only the listed question types per family. When set, families/n_scenes/sweep are ignored.
    plan: list | None = None
    keep_qtypes: dict | None = None


def _rng(seed: int, balance_key: tuple | None) -> random.Random:
    rng = random.Random(seed)
    rng.balance_key = balance_key  # read by blindspot.core.family.coin
    return rng


def build_scene(fam: Family, scene_seed: int, difficulty: dict, balance_key: tuple | None = None):
    """balance_key = (salt..., slot) stratifies yes/no answers across consecutive scenes."""
    scene = fam.sample_scene(_rng(derive_seed(scene_seed, "scene"), balance_key), difficulty)
    questions = fam.questions(scene, _rng(derive_seed(scene_seed, "questions"), balance_key))
    return scene, questions


def render_variant(fam: Family, scene: dict, scene_seed: int, variant: int, difficulty: dict, attempt: int = 0):
    style_rng = random.Random(derive_seed(scene_seed, "style", variant, attempt))
    rr = fam.render(scene, style_rng)
    bg = rr.meta.get("background", (255, 255, 255))
    final, angle = augment.apply_with_angle(rr.image, difficulty,
                                            random.Random(derive_seed(scene_seed, "augment", variant)), bg=tuple(bg))
    rr.meta["_final_angle"] = angle
    return rr, final


def _difficulty(fam: Family, cfg: GenerateConfig, idx: int, rng: random.Random) -> dict:
    axes = fam.all_axes()
    if cfg.sweep:
        if cfg.sweep not in axes:
            raise ValueError(f"family {fam.name!r} has no axis {cfg.sweep!r}; axes: {list(axes)}")
        diff = fam.default_difficulty()
        levels = axes[cfg.sweep]
        diff[cfg.sweep] = levels[idx % len(levels)]
    else:
        diff = fam.sample_difficulty(rng)
    for k, v in cfg.overrides.items():
        if k in axes:
            diff[k] = type(axes[k][0])(v) if not isinstance(axes[k][0], str) else v
    return diff


def generate(cfg: GenerateConfig, out_dir: str | Path, log=print) -> dict:
    out = Path(out_dir)
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    if cfg.plan:
        cfg.families = sorted({name for name, _ in cfg.plan})
        cfg.n_scenes = len(cfg.plan)
    fams = [get_family(n) for n in cfg.families]
    by_name = {f.name: f for f in fams}
    tasks, rejected = [], []
    per_family_idx = {f.name: 0 for f in fams}
    t0 = time.time()

    for i in range(cfg.n_scenes):
        fam = by_name[cfg.plan[i][0]] if cfg.plan else fams[i % len(fams)]
        fidx = per_family_idx[fam.name]
        per_family_idx[fam.name] += 1
        scene_id = f"{fam.name}-{fidx:05d}"
        scene_seed = derive_seed(cfg.seed, fam.name, fidx)
        if cfg.plan:
            difficulty = {**fam.default_difficulty(), **cfg.plan[i][1]}
        else:
            difficulty = _difficulty(fam, cfg, fidx, random.Random(derive_seed(scene_seed, "difficulty")))
        balance_key = (cfg.seed, fam.name, fidx)
        scene, questions = build_scene(fam, scene_seed, difficulty, balance_key)

        sdir = out / "scenes" / scene_id
        sdir.mkdir(exist_ok=True)
        scene_record = {"scene_id": scene_id, "family": fam.name, "family_version": fam.version,
                        "seed": scene_seed, "difficulty": difficulty, "scene": scene}
        (sdir / "scene.json").write_text(json.dumps(scene_record, indent=2, default=str))

        validation = {"variants": {}, "questions": {}}
        q_ok = {}
        for k, q in enumerate(questions):
            qc = check_question(q)
            q_ok[k] = all(c.passed for c in qc)
            validation["questions"][k] = [c.to_dict() for c in qc]
            if not q_ok[k]:
                rejected.append({"scene_id": scene_id, "question": k, "text": q.text,
                                 "failed": [c.to_dict() for c in qc if not c.passed]})

        seen_hashes = set()
        for v in range(cfg.variants):
            # Style variants must actually look different; redraw on a collision.
            for attempt in range(10):
                rr, final = render_variant(fam, scene, scene_seed, v, difficulty, attempt)
                if image_hash(final) not in seen_hashes:
                    break
            seen_hashes.add(image_hash(final))
            checks: list[Check] = fam.verify(scene, rr) + check_image(final, rr.meta)
            # Reproducibility: rebuilding from the seed must give the identical image.
            scene2, _ = build_scene(fam, scene_seed, difficulty, balance_key)
            _, final2 = render_variant(fam, scene2, scene_seed, v, difficulty, attempt)
            h = image_hash(final)
            checks.append(Check("deterministic_from_seed", h == image_hash(final2), h))
            validation["variants"][v] = [c.to_dict() for c in checks]
            if not all(c.passed for c in checks):
                rejected.append({"scene_id": scene_id, "variant": v,
                                 "failed": [c.to_dict() for c in checks if not c.passed]})
                continue
            img_rel = f"scenes/{scene_id}/v{v}.png"
            final.save(out / img_rel)
            keep = (cfg.keep_qtypes or {}).get(fam.name)
            for k, q in enumerate(questions):
                if not q_ok[k] or (keep is not None and q.qtype not in keep):
                    continue
                d = q.to_dict()
                d.pop("meta", None)
                box = fam.target_box(scene, q, rr)
                if box is not None:
                    d["target_box"] = augment.map_box(box, rr.image.size, rr.meta["_final_angle"], final.size)
                tasks.append({
                    "task_id": f"{scene_id}-v{v}-q{k}",
                    "item_id": f"{scene_id}-q{k}",
                    "scene_id": scene_id, "variant": v, "style_attempt": attempt, "family": fam.name,
                    "family_version": fam.version, "seed": scene_seed,
                    "image": img_rel, "image_sha": h, "difficulty": difficulty, **d,
                })
        (sdir / "validation.json").write_text(json.dumps(validation, indent=2))
        if (i + 1) % 25 == 0 or i + 1 == cfg.n_scenes:
            log(f"  {i + 1}/{cfg.n_scenes} scenes, {len(tasks)} tasks, {len(rejected)} rejections")

    with open(out / "tasks.jsonl", "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    with open(out / "rejected.jsonl", "w") as f:
        for r in rejected:
            f.write(json.dumps(r) + "\n")

    manifest = {
        "generator": "blindspot", "generator_version": __version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {"families": cfg.families, "n_scenes": cfg.n_scenes, "seed": cfg.seed,
                   "variants": cfg.variants, "overrides": cfg.overrides, "sweep": cfg.sweep,
                   "targeted": bool(cfg.plan), "keep_qtypes": {k: sorted(v) for k, v in (cfg.keep_qtypes or {}).items()}},
        "families": {f.name: {"version": f.version, "title": f.title, "application": f.application,
                              "why_errors_matter": f.why_errors_matter, "axes": f.all_axes()} for f in fams},
        "counts": {"scenes": cfg.n_scenes, "tasks": len(tasks), "rejections": len(rejected)},
        "dataset_checks": dataset_checks(tasks),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_tasks(run_dir: str | Path) -> list[dict]:
    with open(Path(run_dir) / "tasks.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def open_image(run_dir: str | Path, task: dict) -> Image.Image:
    return Image.open(Path(run_dir) / task["image"])

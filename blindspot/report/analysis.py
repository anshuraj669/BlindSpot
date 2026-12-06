"""Deeper analysis of a model's results: why answers were wrong, where accuracy breaks down,
whether answers survive a restyled picture or a reworded question, and where the model looked.

Every function takes plain records (results joined with their task under r["task"]) and returns
JSON-serialisable data; build.py turns it into HTML.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from blindspot.core.scoring import _norm, _parse_number
from blindspot.core.types import UNKNOWN

NEAR_MISS_TOLERANCES = 3     # a number within 3x the allowed tolerance (or off by 1 for counts) is a near miss
MIN_BIAS_N = 5               # numeric answers needed before reporting a systematic bias


def _signed_error(r: dict) -> float | None:
    t = r["task"]
    if t["answer_type"] not in ("number", "integer") or t["answer"] == UNKNOWN or r.get("parsed") is None:
        return None
    v = _parse_number(r["parsed"])
    return None if v is None else v - float(t["answer"])


def _span(task: dict) -> float | None:
    d = task.get("domain")
    return (d[1] - d[0]) if d and d[1] > d[0] else None


def error_kind(r: dict) -> str | None:
    """What went wrong with one scored answer (None if it was right)."""
    if r["correct"]:
        return None
    t = r["task"]
    if r.get("parsed") is None:
        return "no_answer"
    if not t["answerable"]:
        return "guessed_hidden"
    if r.get("abstained"):
        return "said_unknown"
    if t["answer_type"] in ("number", "integer"):
        err = _signed_error(r)
        if err is None:
            return "unreadable_answer"
        limit = NEAR_MISS_TOLERANCES * t["tolerance"] if t["answer_type"] == "number" else 1
        return "near_miss" if abs(err) <= limit else "far_miss"
    if t["answer_type"] == "boolean":
        return "wrong_yes_no"
    if t["answer_type"] == "choice":
        return "wrong_choice" if _norm(r["parsed"]) in {_norm(c) for c in t["choices"]} else "unreadable_answer"
    return "other"


ERROR_LABELS = {
    "near_miss": "Near miss: number just outside the allowed error",
    "far_miss": "Far off: number badly wrong",
    "wrong_choice": "Picked the wrong item",
    "wrong_yes_no": "Wrong yes/no",
    "guessed_hidden": "Guessed although the answer was hidden",
    "said_unknown": "Said “unknown” although the answer was visible",
    "unreadable_answer": "Answer not in the requested form",
    "no_answer": "No ANSWER line",
    "other": "Other",
}


def failure_analysis(scored: list[dict]) -> dict:
    wrong = [r for r in scored if not r["correct"]]
    kinds = Counter(error_kind(r) for r in wrong)

    # systematic bias: mean signed error as a share of the scale, per family/question type
    groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in scored:
        err, span = _signed_error(r), _span(r["task"])
        if err is not None and span:
            groups[f"{r['task']['family']}/{r['task']['qtype']}"].append((err, err / span))
    bias = []
    for key, errs in groups.items():
        if len(errs) < MIN_BIAS_N:
            continue
        mean_rel = sum(e[1] for e in errs) / len(errs)
        mean_abs = sum(abs(e[0]) for e in errs) / len(errs)
        same_sign = max(sum(e[0] > 0 for e in errs), sum(e[0] < 0 for e in errs)) / len(errs)
        bias.append({"group": key, "n": len(errs), "mean_error_pct_of_scale": round(mean_rel * 100, 2),
                     "mean_abs_error": round(mean_abs, 4), "same_direction": round(same_sign, 3),
                     "mean_error": round(sum(e[0] for e in errs) / len(errs), 4)})
    bias.sort(key=lambda b: -abs(b["mean_error_pct_of_scale"]))

    # confusions: which wrong answer replaced which right one, when it happens more than once
    pairs = Counter((str(r["task"]["answer"]), r["parsed"].strip())
                    for r in wrong if r["task"]["answer_type"] == "choice" and r["task"]["answerable"]
                    and r.get("parsed") and error_kind(r) == "wrong_choice")
    confusions = [{"expected": a, "answered": b, "n": n} for (a, b), n in pairs.most_common(8) if n >= 2]

    # yes/no lean: does the model say "yes" more often than the truth warrants?
    yn = [r for r in scored if r["task"]["answer_type"] == "boolean" and r["task"]["answerable"]
          and r.get("parsed") and _norm(r["parsed"]).split(" ")[0] in ("yes", "no", "true", "false")]
    yes_lean = None
    if len(yn) >= MIN_BIAS_N:
        said = sum(_norm(r["parsed"]).split(" ")[0] in ("yes", "true") for r in yn) / len(yn)
        truth = sum(r["task"]["answer"] is True for r in yn) / len(yn)
        yes_lean = {"n": len(yn), "said_yes": round(said, 3), "truly_yes": round(truth, 3)}
    return {"n_wrong": len(wrong), "kinds": dict(kinds.most_common()), "bias": bias,
            "confusions": confusions, "yes_lean": yes_lean}


def breaking_points(by_axis: dict, manifest: dict, min_n: int) -> list[dict]:
    """Accuracy at each level of each difficulty axis, levels in easiest -> hardest order.
    drop = accuracy at the easiest well-sampled level minus the hardest well-sampled level."""
    out = []
    for fam, info in manifest.get("families", {}).items():
        for axis, levels in info.get("axes", {}).items():
            pts = [(lv, by_axis.get(f"{fam}.{axis}={lv}")) for lv in levels]
            pts = [(lv, a) for lv, a in pts if a and a["n"]]
            if len(pts) < 2:
                continue
            solid = [(lv, a) for lv, a in pts if a["n"] >= min_n]
            drop = (solid[0][1]["acc"] - solid[-1][1]["acc"]) if len(solid) >= 2 else None
            out.append({"family": fam, "axis": axis, "levels": [str(lv) for lv, _ in pts],
                        "points": [a for _, a in pts], "drop": round(drop, 4) if drop is not None else None,
                        "from": [str(solid[0][0]), solid[0][1]["acc"]] if len(solid) >= 2 else None,
                        "to": [str(solid[-1][0]), solid[-1][1]["acc"]] if len(solid) >= 2 else None})
    out.sort(key=lambda b: -(b["drop"] if b["drop"] is not None else -9))
    return out


def style_flips(scored: list[dict], limit: int = 12) -> dict:
    """Items drawn in several picture styles where the model was right on one and wrong on another."""
    items = defaultdict(list)
    for r in scored:
        items[r["task"]["item_id"]].append(r)
    multi = {k: v for k, v in items.items() if len(v) > 1}
    flips = [sorted(v, key=lambda r: r["task"]["variant"]) for v in multi.values()
             if any(r["correct"] for r in v) and not all(r["correct"] for r in v)]
    examples = [{"item_id": v[0]["task"]["item_id"], "question": v[0]["task"]["text"],
                 "answer": v[0]["task"]["answer"],
                 "variants": [{"task_id": r["task_id"], "image": r["task"]["image"], "parsed": r.get("parsed"),
                               "correct": r["correct"]} for r in v]} for v in flips[:limit]]
    return {"items": len(multi), "flipped": len(flips),
            "rate": round(len(flips) / len(multi), 4) if multi else None, "examples": examples}


def _canon(r: dict) -> str | None:
    """An answer reduced to its meaning: numbers as numbers, yes/no as yes/no, words normalised."""
    p = r.get("parsed")
    if p is None:
        return None
    t = r["task"]["answer_type"] if "task" in r else None
    if r.get("abstained"):
        return "unknown"
    if t in ("number", "integer"):
        v = _parse_number(p)
        return None if v is None else f"{v:g}"
    w = _norm(p)
    if t == "boolean":
        w = w.split(" ")[0]
        return {"true": "yes", "y": "yes", "false": "no", "n": "no"}.get(w, w)
    return w


def robustness(base: dict[str, dict], styles: dict[int, dict[str, dict]]) -> dict | None:
    """base / styles[s]: task_id -> scored record. Compares answers to the same question asked in
    other words. answer_changed: where every wording gave an answer, how often the answers differ
    in meaning. format_lost: how often some wording got no usable answer while another did."""
    if not styles:
        return None
    common = set(base)
    for recs in styles.values():
        common &= set(recs)
    if not common:
        return None
    every = {0: base, **styles}
    changed = compared = lost = flipped = 0
    for tid in common:
        answers = [_canon(every[s][tid]) for s in every]
        flipped += len({bool(every[s][tid]["correct"]) for s in every}) > 1
        if all(a is not None for a in answers):
            compared += 1
            changed += len(set(answers)) > 1
        elif any(a is not None for a in answers):
            lost += 1
    acc = {s: round(sum(bool(every[s][t]["correct"]) for t in common) / len(common), 4) for s in every}
    return {"n": len(common), "accuracy_by_wording": acc, "compared": compared,
            "answer_changed": round(changed / compared, 4) if compared else None,
            "format_lost": round(lost / len(common), 4), "verdict_changed": round(flipped / len(common), 4)}


def grounding(recs: list[dict]) -> dict | None:
    """2x2: answer right/wrong x pointed inside/outside the evidence; plus how often no location came back."""
    if not recs:
        return None
    located = [r for r in recs if r.get("looked_right") is not None]
    cells = Counter((bool(r["correct"]), bool(r["looked_right"])) for r in located)
    return {"n": len(recs), "located": len(located),
            "looked_right": round(sum(r["looked_right"] for r in located) / len(located), 4) if located else None,
            "right_answer_right_place": cells[(True, True)], "right_answer_wrong_place": cells[(True, False)],
            "wrong_answer_right_place": cells[(False, True)], "wrong_answer_wrong_place": cells[(False, False)]}

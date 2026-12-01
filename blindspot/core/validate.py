"""Generic validation applied to every task, whatever its family.

Three layers:
  * question checks: the answer is well-formed and unambiguous
  * scene checks:    the family's independent pixel checks + reproducibility
  * dataset checks:  answer balance and duplicates across the whole set
                     (so a model can't score well by always guessing "yes")
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

from PIL import Image

from .types import ANSWER_TYPES, UNKNOWN, Check, Question

MIN_IMAGE_SIDE = 256
MIN_TEXT_PX = 10
MAX_MAJORITY_SHARE = 0.75


def image_hash(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()[:16]


def check_question(q: Question) -> list[Check]:
    checks = [Check("answer_type_known", q.answer_type in ANSWER_TYPES, q.answer_type)]
    checks.append(Check("answer_well_formed", _well_formed(q), repr(q.answer)))
    if q.answer_type == "choice":
        ok = bool(q.choices) and len(set(q.choices)) == len(q.choices) >= 2
        checks.append(Check("choices_valid", ok, str(q.choices)))
    if q.margin is not None and q.min_margin is not None:
        checks.append(Check(
            "unambiguous_margin", q.margin >= q.min_margin,
            f"margin={q.margin:.3g} required>={q.min_margin:.3g}",
        ))
    if q.answerable and q.domain and q.answer_type in ("number", "integer"):
        lo, hi = q.domain
        checks.append(Check("answer_in_domain", lo <= float(q.answer) <= hi, f"{q.answer} in [{lo}, {hi}]"))
    if q.answer_type == "number":
        checks.append(Check("tolerance_positive", q.tolerance > 0, str(q.tolerance)))
    return checks


def _well_formed(q: Question) -> bool:
    if q.answer == UNKNOWN:
        return True
    if q.answer_type == "number":
        return isinstance(q.answer, (int, float)) and not isinstance(q.answer, bool)
    if q.answer_type == "integer":
        return isinstance(q.answer, int) and not isinstance(q.answer, bool)
    if q.answer_type == "boolean":
        return isinstance(q.answer, bool)
    if q.answer_type == "choice":
        return q.choices is not None and q.answer in q.choices
    return False


def check_image(img: Image.Image, meta: dict) -> list[Check]:
    w, h = img.size
    checks = [Check("image_size", min(w, h) >= MIN_IMAGE_SIDE, f"{w}x{h}")]
    if "min_text_px" in meta:
        px = meta["min_text_px"]
        checks.append(Check("text_legible_size", px >= MIN_TEXT_PX, f"smallest text {px}px >= {MIN_TEXT_PX}px"))
    return checks


def dataset_checks(tasks: list[dict]) -> dict:
    """Answer-balance and duplicate checks across all generated tasks."""
    by_group: dict[tuple, Counter] = defaultdict(Counter)
    for t in tasks:
        if t["answer_type"] in ("boolean", "choice"):
            key = (t["family"], t["qtype"])
            ans = t["answer"]
            # For choices, balance is about position/identity being unpredictable;
            # we measure the share of the most common answer value.
            by_group[key][str(ans)] += 1
    balance = []
    for (fam, qtype), counts in sorted(by_group.items()):
        total = sum(counts.values())
        top, n = counts.most_common(1)[0]
        share = n / total
        balance.append({
            "family": fam, "qtype": qtype, "n": total, "most_common": top,
            "share": round(share, 3), "ok": total < 8 or share <= MAX_MAJORITY_SHARE,
        })
    seen = Counter((t["image_sha"], t["text"]) for t in tasks)
    dupes = sum(c - 1 for c in seen.values() if c > 1)
    return {"answer_balance": balance, "duplicate_tasks": dupes}

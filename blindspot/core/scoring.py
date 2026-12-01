"""Prompt construction, answer parsing and scoring (family-independent)."""

from __future__ import annotations

import re

from .types import UNKNOWN

_ANSWER_RE = re.compile(r"ANSWER\s*[:：]\s*(.+)", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|[-+]?\.\d+")
_UNKNOWN_WORDS = {"unknown", "cannot be determined", "can't be determined", "not visible",
                  "cannot determine", "undeterminable", "n/a", "unclear", "not determinable"}
_TRUE = {"yes", "true", "y"}
_FALSE = {"no", "false", "n"}


def format_hint(task: dict) -> str:
    t = task["answer_type"]
    if t == "number":
        return "Give the answer as a single number (no units)."
    if t == "integer":
        return "Give the answer as a single whole number."
    if t == "boolean":
        return "Answer yes or no."
    if t == "choice":
        return "Answer with exactly one of: " + ", ".join(task["choices"]) + "."
    raise ValueError(t)


def build_prompt(task: dict, text_only: bool = False) -> str:
    lines = []
    if text_only:
        # Text-only probe: is the task guessable without the image?
        lines.append("No image is available. Give your best guess anyway.")
    lines += [task["text"], "", format_hint(task)]
    if not text_only:
        lines.append("If the image does not contain enough information to answer, give: ANSWER: unknown")
    lines.append("End your reply with exactly one line of the form:  ANSWER: <your answer>")
    return "\n".join(lines)


def extract_answer(raw: str) -> str | None:
    if not raw:
        return None
    matches = _ANSWER_RE.findall(raw)
    if not matches:
        return None
    ans = matches[-1].strip().strip("*`'\" ").rstrip(".")
    return ans or None


def _is_unknown(s: str) -> bool:
    s = s.lower().strip()
    return s in _UNKNOWN_WORDS or s.startswith("unknown") or "cannot be determined" in s


def _parse_number(s: str) -> float | None:
    m = _NUM_RE.search(s.replace("−", "-"))
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def score(task: dict, raw: str) -> dict:
    """Return {parsed, correct, abstained, reason}."""
    parsed = extract_answer(raw)
    out = {"parsed": parsed, "correct": False, "abstained": False, "reason": ""}
    if parsed is None:
        out["reason"] = "no ANSWER line"
        return out
    expected = task["answer"]
    if _is_unknown(parsed):
        out["abstained"] = True
        out["correct"] = expected == UNKNOWN
        out["reason"] = "abstained"
        return out
    if expected == UNKNOWN:
        out["reason"] = "answered an unanswerable question"
        return out

    t = task["answer_type"]
    if t in ("number", "integer"):
        val = _parse_number(parsed)
        if val is None:
            out["reason"] = "not a number"
            return out
        if t == "integer":
            out["correct"] = abs(val - int(expected)) < 1e-9
        else:
            out["correct"] = abs(val - float(expected)) <= float(task["tolerance"]) + 1e-9
        out["reason"] = f"error={val - float(expected):+.4g}"
    elif t == "boolean":
        word = _norm(parsed).split(" ")[0] if parsed else ""
        if word in _TRUE:
            out["correct"] = expected is True
        elif word in _FALSE:
            out["correct"] = expected is False
        else:
            out["reason"] = "not yes/no"
    elif t == "choice":
        norm = _norm(parsed)
        options = {_norm(c): c for c in task["choices"]}
        chosen = options.get(norm)
        if chosen is None:  # tolerate "The B bar" style answers if exactly one option appears
            hits = [c for n, c in options.items() if re.search(rf"\b{re.escape(n)}\b", norm)]
            chosen = hits[0] if len(hits) == 1 else None
        if chosen is None:
            out["reason"] = "not one of the choices"
        else:
            out["correct"] = chosen == expected
    return out

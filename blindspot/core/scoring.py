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


PROMPT_STYLES = 3   # style 0 is the standard prompt; 1 and 2 ask the same thing in other words


def build_prompt(task: dict, text_only: bool = False, style: int = 0, grounding: bool = False) -> str:
    """style 1/2 reword the same request (robustness probe: a model that reads the image shouldn't
    change its answer). grounding adds "where did you look?" as a LOCATION line."""
    hint = format_hint(task)
    unknown = "If the image does not contain enough information to answer, give: ANSWER: unknown"
    if style == 1:
        lines = ["Look at the image and answer this question.", f"Question: {task['text']}", hint]
        if not text_only:
            lines.append("Answer unknown if the image doesn't show enough to tell.")
        lines.append("Put your final answer on the last line, written as  ANSWER: <answer>")
    elif style == 2:
        lines = [f"Task: {hint}", "", task["text"], ""]
        if not text_only:
            lines.append("(Reply ANSWER: unknown when the answer can't be read from the image.)")
        lines.append("Required last line -> ANSWER: <your answer>")
    else:
        lines = [task["text"], "", hint]
        if not text_only:
            lines.append(unknown)
        lines.append("End your reply with exactly one line of the form:  ANSWER: <your answer>")
    if text_only:
        # Text-only probe: is the task guessable without the image?
        lines.insert(0, "No image is available. Give your best guess anyway.")
    if grounding and not text_only:
        lines.insert(-1, "Also say where in the image you found the information, as the position of its centre "
                         "in percent of the image width and height (0,0 = top-left corner, 100,100 = bottom-right), "
                         "on a line of the form:  LOCATION: <x>, <y>")
    return "\n".join(lines)


_LOC_RE = re.compile(r"LOCATION\s*[:：]\s*\(?\s*(?:x\s*=\s*)?(-?\d+(?:\.\d+)?)\s*%?\s*[,;\s]\s*(?:y\s*=\s*)?"
                     r"(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def extract_location(raw: str | None) -> tuple[float, float] | None:
    """(x, y) as fractions 0-1 from a 'LOCATION: 40, 65' line, or None."""
    m = _LOC_RE.findall(raw or "")
    if not m:
        return None
    x, y = (float(v) for v in m[-1])
    return x / 100, y / 100


def grounding_hit(task: dict, raw: str | None, slack: float = 0.03) -> bool | None:
    """Did the model point inside the evidence box? None if it gave no location."""
    loc = extract_location(raw)
    if loc is None or not task.get("target_box"):
        return None
    x0, y0, x1, y1 = task["target_box"]
    return x0 - slack <= loc[0] <= x1 + slack and y0 - slack <= loc[1] <= y1 + slack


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

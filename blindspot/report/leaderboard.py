"""Leaderboard across runs: every model that was evaluated in any run folder, ranked.

    blindspot leaderboard runs          -> runs/leaderboard.html

Scores are pooled over every run a model took part in. Different runs contain different tasks,
so the table also shows, for each pair of top models, results on the runs they share.
"""

from __future__ import annotations

import html
from collections import defaultdict
from pathlib import Path

from blindspot.report.build import BASELINES, GLASS_CSS, MIN_N, _family_label, _pct_ci, compute, wilson


def _esc(x) -> str:
    return html.escape(str(x))


def collect(root: Path) -> dict:
    """{model: {"runs": {run: overall}, "families": {fam: [correct, n]}, "correct", "n"}} plus run info."""
    models: dict[str, dict] = defaultdict(lambda: {"runs": {}, "families": defaultdict(lambda: [0, 0]),
                                                   "correct": 0, "n": 0})
    runs = []
    for run in sorted(p for p in root.iterdir() if (p / "tasks.jsonl").exists() and (p / "results").is_dir()):
        try:
            metrics = compute(run)
        except Exception as exc:   # an unreadable run shouldn't break the leaderboard
            runs.append({"name": run.name, "error": str(exc)})
            continue
        main = {r["model"]: r for r in metrics["runs"].values() if not r["text_only"] and r["overall"]["n"]}
        if not main:
            continue
        runs.append({"name": run.name, "tasks": metrics["n_tasks"], "models": sorted(main)})
        for name, r in main.items():
            m = models[name]
            m["runs"][run.name] = r["overall"]
            m["correct"] += r["overall"]["correct"]
            m["n"] += r["overall"]["n"]
            for fam, a in r["by_family"].items():
                m["families"][fam][0] += a["correct"]
                m["families"][fam][1] += a["n"]
    return {"models": models, "runs": runs}


def head_to_head(models: dict, a: str, b: str) -> dict | None:
    shared = sorted(set(models[a]["runs"]) & set(models[b]["runs"]))
    if not shared:
        return None
    ca = sum(models[a]["runs"][r]["correct"] for r in shared)
    na = sum(models[a]["runs"][r]["n"] for r in shared)
    cb = sum(models[b]["runs"][r]["correct"] for r in shared)
    nb = sum(models[b]["runs"][r]["n"] for r in shared)
    return {"runs": shared, "a": ca / na if na else None, "b": cb / nb if nb else None}


def build_leaderboard(root: str | Path, out: str | Path | None = None) -> Path:
    root = Path(root)
    data = collect(root)
    models = data["models"]
    ranked = sorted(models.items(), key=lambda kv: -(kv[1]["correct"] / kv[1]["n"] if kv[1]["n"] else 0))
    families = sorted({f for m in models.values() for f in m["families"]})

    rows = ""
    for rank, (name, m) in enumerate(ranked, 1):
        lo, hi = wilson(m["correct"], m["n"])
        overall = {"acc": m["correct"] / m["n"], "lo": lo, "hi": hi}
        cells = ""
        for f in families:
            c, n = m["families"].get(f, (0, 0))
            if not n:
                cells += "<td>–</td>"
                continue
            flo, fhi = wilson(c, n)
            faded = " class=few" if n < MIN_N else ""
            cells += f"<td{faded} title='{c}/{n}'>{_pct_ci({'acc': c / n, 'lo': flo, 'hi': fhi})}</td>"
        base = " class=baseline" if name in BASELINES else ""
        rows += (f"<tr{base}><td>{rank}</td><td><b>{_esc(name)}</b></td><td><b>{_pct_ci(overall)}</b></td>"
                 f"<td>{m['n']}</td><td>{len(m['runs'])}</td>{cells}</tr>")

    real = [n for n, _ in ranked if n not in BASELINES]
    h2h = ""
    for i, a in enumerate(real[:5]):
        for b in real[i + 1:5]:
            h = head_to_head(models, a, b)
            if h and h["a"] is not None and h["b"] is not None:
                h2h += (f"<tr><td>{_esc(a)}</td><td>{h['a']:.0%}</td><td>{_esc(b)}</td><td>{h['b']:.0%}</td>"
                        f"<td>{len(h['runs'])}: {_esc(', '.join(h['runs']))}</td></tr>")
    run_rows = "".join(
        f"<tr><td><a href='{_esc(r['name'])}/report/index.html'>{_esc(r['name'])}</a></td><td>{r.get('tasks', '–')}</td>"
        f"<td>{_esc(', '.join(r.get('models', [])) or r.get('error', ''))}</td></tr>" for r in data["runs"])
    fam_heads = "".join(f"<th>{_esc(_family_label(f))}</th>" for f in families)
    page = (
        f"<!doctype html><html><head><meta charset=utf-8><title>BlindSpot leaderboard</title><style>{GLASS_CSS}"
        "tr.baseline td{color:#8a919b}tr td.few,td.few{color:#9aa1ab}</style></head><body><div class=report-shell>"
        "<header><span class=report-kicker>BLINDSPOT / LEADERBOARD</span><h1>Model leaderboard</h1>"
        f"<p>Every model evaluated in {len(data['runs'])} run folders under {_esc(root)}, ranked by the share of "
        "questions answered correctly.</p></header><main class=report-content>"
        "<p class=note>Scores are pooled over all runs a model took part in, with 95% ranges. Runs contain different "
        "tasks, so for a fair comparison see the head-to-head table: the same runs for both models. Faded cells are "
        f"based on fewer than {MIN_N} questions; grey rows are baselines.</p>"
        f"<table><tr><th>#</th><th>Model</th><th>Score (95% range)</th><th>Questions</th><th>Runs</th>{fam_heads}</tr>"
        f"{rows}</table>"
        + ("<h2>Head to head on the same runs</h2><table><tr><th>Model</th><th>Score</th><th>Model</th><th>Score</th>"
           f"<th>Shared runs</th></tr>{h2h}</table>" if h2h else "")
        + f"<h2>Runs</h2><table><tr><th>Run</th><th>Tasks</th><th>Models</th></tr>{run_rows}</table>"
        "</main></div></body></html>")
    path = Path(out) if out else root / "leaderboard.html"
    path.write_text(page, encoding="utf-8")
    return path

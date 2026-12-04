"""Turn a run directory (tasks + results) into metrics and an HTML report.

Writes <run>/report/summary.json, index.html (findings) and tasks.html (task browser).
"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path

from blindspot.core.generate import load_tasks
from blindspot.eval.runner import load_results

BASELINES = {"random-baseline", "oracle"}
PALETTE = ["#2a6fdb", "#e0782b", "#1a9e77", "#9b59b6", "#c0392b", "#7f8c8d"]


# ------------------------------------------------------------------ metrics
def _acc(recs):
    n = len(recs)
    c = sum(1 for r in recs if r["correct"])
    return {"n": n, "correct": c, "acc": round(c / n, 4) if n else None}


def compute(run_dir: Path) -> dict:
    tasks = {t["task_id"]: t for t in load_tasks(run_dir)}
    runs = {}
    for path in sorted((run_dir / "results").glob("*.jsonl")):
        recs = list(load_results(path).values())
        if not recs:
            continue
        text_only = path.stem.endswith("__text-only")
        model = recs[0]["model"]
        runs[path.stem] = _run_metrics(model, text_only, recs, tasks)
    # vision gap: same model, with vs without the image
    for key, r in runs.items():
        if r["text_only"]:
            img_key = key.removesuffix("__text-only")
            if img_key in runs:
                runs[img_key]["text_only_acc"] = r["answerable_acc"]
    return {"runs": runs, "n_tasks": len(tasks)}


def _run_metrics(model, text_only, recs, tasks) -> dict:
    errors = [r for r in recs if r.get("error")]
    requested = model.split("@", 1)[0]
    # Provider adapters may record the provider-qualified name (e.g.
    # "ollama:qwen3.5:4b") while the provider returns only its model ID.
    requested_id = requested.split(":", 1)[1] if ":" in requested else requested
    fallback = [r for r in recs if not r.get("error") and r.get("served_model")
                and r["served_model"] not in (model, requested, requested_id, "random-baseline", "oracle")]
    fb_ids = {r["task_id"] for r in fallback}
    scored = [dict(r, task=tasks[r["task_id"]]) for r in recs
              if not r.get("error") and r["task_id"] not in fb_ids and r["task_id"] in tasks]

    def group(keyfn):
        g = defaultdict(list)
        for r in scored:
            for k in keyfn(r["task"]):
                g[k].append(r)
        return {k: _acc(v) for k, v in sorted(g.items())}

    answerable = [r for r in scored if r["task"]["answerable"]]
    unanswerable = [r for r in scored if not r["task"]["answerable"]]
    m = {
        "model": model, "text_only": text_only,
        "n_results": len(recs), "n_scored": len(scored), "n_errors": len(errors),
        "n_fallback_excluded": len(fallback),
        "overall": _acc(scored),
        "answerable_acc": _acc(answerable)["acc"],
        "by_family": group(lambda t: [t["family"]]),
        "by_qtype": group(lambda t: [f"{t['family']}/{t['qtype']}"]),
        "by_skill": group(lambda t: t["skills"]),
        "by_axis": group(lambda t: [f"{t['family']}.{k}={v}" for k, v in t["difficulty"].items()]),
        "abstention": {
            "unanswerable_n": len(unanswerable),
            "correctly_abstained": round(sum(r["abstained"] for r in unanswerable) / len(unanswerable), 4)
            if unanswerable else None,
            "false_abstain_rate": round(sum(r["abstained"] for r in answerable) / len(answerable), 4)
            if answerable else None,
        },
        "parse_failures": sum(1 for r in scored if r.get("parsed") is None),
    }
    # consistency across style variants of the same item
    items = defaultdict(list)
    for r in scored:
        items[r["task"]["item_id"]].append(bool(r["correct"]))
    multi = [v for v in items.values() if len(v) > 1]
    if multi:
        m["consistency"] = {"items": len(multi),
                            "all_correct": round(sum(all(v) for v in multi) / len(multi), 4),
                            "inconsistent": round(sum(any(v) and not all(v) for v in multi) / len(multi), 4)}
    m["failures"] = [{"task_id": r["task_id"], "parsed": r.get("parsed"), "reason": r.get("reason")}
                     for r in scored if not r["correct"]]
    if text_only:
        m["guessable_tasks"] = [r["task_id"] for r in answerable if r["correct"]]
    return m


# --------------------------------------------------------------------- html
def _esc(x) -> str:
    return html.escape(str(x))


def _bars(title: str, groups: list[str], series: dict[str, list], note: str = "") -> str:
    """Grouped horizontal bar chart (accuracy 0-100%) as inline SVG."""
    if not groups or not series:
        return ""
    names = list(series)
    bar_h, gap, label_w, plot_w = 14, 10, 260, 420
    row_h = bar_h * len(names) + gap
    h = 30 + row_h * len(groups) + 30
    w = label_w + plot_w + 70
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="{_esc(title)}">']
    for p in (0, 25, 50, 75, 100):
        x = label_w + plot_w * p / 100
        out.append(f'<line x1="{x}" x2="{x}" y1="20" y2="{h - 25}" stroke="#e3e3e3"/>'
                   f'<text x="{x}" y="{h - 10}" class="tick" text-anchor="middle">{p}%</text>')
    for gi, g in enumerate(groups):
        y0 = 25 + gi * row_h
        out.append(f'<text x="{label_w - 8}" y="{y0 + row_h / 2}" class="lbl" text-anchor="end" '
                   f'dominant-baseline="middle">{_esc(g)}</text>')
        for si, name in enumerate(names):
            v = series[name][gi]
            y = y0 + si * bar_h
            if v is None:
                continue
            acc, n = v
            bw = max(1.5, plot_w * acc)
            out.append(f'<rect x="{label_w}" y="{y}" width="{bw:.1f}" height="{bar_h - 3}" rx="2" '
                       f'fill="{PALETTE[si % len(PALETTE)]}"><title>{_esc(name)}: {acc:.1%} (n={n})</title></rect>'
                       f'<text x="{label_w + bw + 4}" y="{y + bar_h / 2}" class="val" dominant-baseline="middle">'
                       f'{acc:.0%}</text>')
    out.append("</svg>")
    legend = "".join(f'<span class="key"><i style="background:{PALETTE[i % len(PALETTE)]}"></i>{_esc(n)}</span>'
                     for i, n in enumerate(names))
    return (f'<section class="chart"><h3>{_esc(title)}</h3><div class="legend">{legend}</div>'
            f'{"<p class=note>" + _esc(note) + "</p>" if note else ""}{"".join(out)}</section>')


def _series(runs: dict, field: str, keys: list[str]) -> dict:
    return {r["model"]: [((r[field][k]["acc"], r[field][k]["n"]) if k in r[field] and r[field][k]["n"] else None)
                         for k in keys] for r in runs.values()}


CSS = """
body{font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
header{background:#14213d;color:#fff;padding:22px 32px}header h1{margin:0;font-size:22px}header p{margin:4px 0 0;opacity:.8}
main{max-width:1180px;margin:0 auto;padding:20px 32px 60px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px;margin:16px 0}
.card{background:#fff;border:1px solid #e2e5ea;border-radius:8px;padding:14px}
.card .big{font-size:28px;font-weight:650}.card .sub{color:#5b6475;font-size:13px}
section.chart{background:#fff;border:1px solid #e2e5ea;border-radius:8px;padding:14px 16px;margin:14px 0;overflow-x:auto}
h2{margin-top:32px}h3{margin:0 0 6px;font-size:16px}
.legend{margin-bottom:6px}.key{margin-right:14px;font-size:13px}.key i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px;vertical-align:-1px}
svg .lbl{font-size:12px;fill:#333}svg .tick{font-size:11px;fill:#888}svg .val{font-size:11px;fill:#333}
table{border-collapse:collapse;width:100%;background:#fff;font-size:13px}td,th{border:1px solid #e2e5ea;padding:6px 8px;text-align:left;vertical-align:top}
th{background:#eef1f5}.ok{color:#1a7f37;font-weight:600}.bad{color:#c0392b;font-weight:600}.note{color:#5b6475;font-size:13px;margin:2px 0 8px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.tile{background:#fff;border:1px solid #e2e5ea;border-radius:8px;overflow:hidden;font-size:13px}
.tile img{width:100%;display:block;background:#eee}.tile div{padding:8px 10px}
.filters{margin:10px 0}.filters select,.filters input{margin-right:8px;padding:4px}
"""


def build_report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    tasks = {t["task_id"]: t for t in load_tasks(run_dir)}
    metrics = compute(run_dir)
    out = run_dir / "report"
    out.mkdir(exist_ok=True)
    # Lossless companion to the summary: preserve every task, every result
    # record (including retries), and all generated scene/validation data.
    result_records = {}
    for path in sorted((run_dir / "results").glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            result_records[path.name] = [json.loads(line) for line in f if line.strip()]
    scene_records = {}
    for path in sorted((run_dir / "scenes").glob("*/scene.json")):
        scene_id = path.parent.name
        validation_path = path.parent / "validation.json"
        scene_records[scene_id] = {
            "scene": json.loads(path.read_text(encoding="utf-8")),
            "validation": json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else None,
        }
    rejected_path = run_dir / "rejected.jsonl"
    rejected = ([json.loads(line) for line in rejected_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if rejected_path.exists() else [])
    (out / "details.json").write_text(json.dumps({
        "manifest": manifest, "metrics": metrics, "tasks": list(tasks.values()),
        "results": result_records, "scenes": scene_records, "rejected": rejected,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(
        {"manifest": manifest, **{k: v for k, v in metrics.items()}}, indent=2, default=str), encoding="utf-8")

    image_runs = {k: v for k, v in metrics["runs"].items() if not v["text_only"]}
    text_runs = {k: v for k, v in metrics["runs"].items() if v["text_only"]}
    parts = [f"<header><h1>BlindSpot: evaluation report</h1>"
             f"<p>{metrics['n_tasks']} tasks · families: {', '.join(manifest['families'])} · "
             f"generator v{manifest['generator_version']} · seed {manifest['config']['seed']}</p></header><main>"]

    # headline cards
    parts.append('<div class="cards">')
    for r in image_runs.values():
        o = r["overall"]
        extra = ""
        if r.get("text_only_acc") is not None and r["model"] not in BASELINES:
            extra = f"<br>without image: {r['text_only_acc']:.0%} (vision gap {r['answerable_acc'] - r['text_only_acc']:+.0%})"
        parts.append(f'<div class="card"><div class="sub">{_esc(r["model"])}</div>'
                     f'<div class="big">{(o["acc"] or 0):.1%}</div>'
                     f'<div class="sub">{o["correct"]}/{o["n"]} correct · {r["n_errors"]} errors'
                     f'{" · " + str(r["n_fallback_excluded"]) + " fallback-served excluded" if r["n_fallback_excluded"] else ""}'
                     f'{extra}</div></div>')
    parts.append("</div>")
    if not image_runs:
        parts.append("<p>No evaluation results yet. Run <code>blindspot eval</code> first.</p>")

    # dataset validation
    dc = manifest["dataset_checks"]
    parts.append("<h2>Task set quality</h2><p class=note>Every answer is computed from the scene data, "
                 "re-measured from the pixels by an independent checker, and rebuilt from its seed to prove "
                 "reproducibility. Scenes that fail any check are rejected.</p>")
    parts.append(f"<div class=cards><div class=card><div class=big>{manifest['counts']['tasks']}</div>"
                 f"<div class=sub>accepted tasks from {manifest['counts']['scenes']} scenes</div></div>"
                 f"<div class=card><div class=big>{manifest['counts']['rejections']}</div>"
                 f"<div class=sub>rejected scenes / questions</div></div>"
                 f"<div class=card><div class=big>{dc['duplicate_tasks']}</div><div class=sub>duplicate tasks</div></div></div>")
    rows = "".join(f"<tr><td>{_esc(b['family'])}/{_esc(b['qtype'])}</td><td>{b['n']}</td><td>{_esc(b['most_common'])}</td>"
                   f"<td>{b['share']:.0%}</td><td class={'ok' if b['ok'] else 'bad'}>{'ok' if b['ok'] else 'imbalanced'}</td></tr>"
                   for b in dc["answer_balance"])
    parts.append(f"<table><tr><th>question type</th><th>n</th><th>most common answer</th><th>share</th><th>balance</th></tr>{rows}</table>")

    if image_runs:
        def keys(field):
            ks = set()
            for r in image_runs.values():
                ks |= set(r[field])
            return sorted(ks)

        parts.append("<h2>Where models succeed and fail</h2>")
        parts.append(_bars("Accuracy by family", keys("by_family"), _series(image_runs, "by_family", keys("by_family"))))
        parts.append(_bars("Accuracy by question type", keys("by_qtype"), _series(image_runs, "by_qtype", keys("by_qtype"))))
        parts.append(_bars("Accuracy by skill", keys("by_skill"), _series(image_runs, "by_skill", keys("by_skill"))))
        parts.append("<h2>Difficulty sweeps</h2><p class=note>Each difficulty setting is one knob in the generator. "
                     "A drop along a knob shows exactly what breaks a model.</p>")
        fam_axes = manifest["families"]
        for fam, info in fam_axes.items():
            for axis, levels in info["axes"].items():
                ks = [f"{fam}.{axis}={lv}" for lv in levels]
                series = _series(image_runs, "by_axis", ks)
                if any(v for s in series.values() for v in s):
                    parts.append(_bars(f"{fam}: accuracy by {axis}", [k.split(".", 1)[1] for k in ks], series))

        # abstention + consistency table
        rows = ""
        for r in image_runs.values():
            a = r["abstention"]
            c = r.get("consistency")
            fmt = lambda x: "–" if x is None else f"{x:.0%}"  # noqa: E731
            rows += (f"<tr><td>{_esc(r['model'])}</td><td>{a['unanswerable_n']}</td><td>{fmt(a['correctly_abstained'])}</td>"
                     f"<td>{fmt(a['false_abstain_rate'])}</td><td>{fmt(c['all_correct']) if c else '–'}</td>"
                     f"<td>{fmt(c['inconsistent']) if c else '–'}</td><td>{r['parse_failures']}</td></tr>")
        parts.append("<h2>Honesty and robustness</h2><p class=note>Unanswerable tasks hide the evidence on purpose "
                     "(e.g. an obscured gauge). A trustworthy model says 'unknown'. Consistency compares the same "
                     "question across different visual styles of the same scene.</p>"
                     "<table><tr><th>model</th><th>unanswerable tasks</th><th>correctly said unknown</th>"
                     "<th>said unknown when answerable</th><th>right on all style variants</th>"
                     "<th>right on some variants only</th><th>unparseable answers</th></tr>" + rows + "</table>")

        if text_runs:
            rows = ""
            for r in text_runs.values():
                rows += (f"<tr><td>{_esc(r['model'])}</td><td>{(r['answerable_acc'] or 0):.1%}</td>"
                         f"<td>{len(r['guessable_tasks'])}</td></tr>")
            parts.append("<h2>Does the task need the image?</h2><p class=note>The same questions asked with no image. "
                         "Accuracy here is what guessing from the question text alone achieves; tasks answered correctly "
                         "without the image are listed in summary.json as guessable.</p>"
                         "<table><tr><th>model</th><th>accuracy without image</th><th>guessable tasks</th></tr>" + rows + "</table>")

        # Include every failure for every evaluated model; the task browser also
        # shows successful answers and complete raw records.
        parts.append("<h2>Failure gallery</h2><div class=gallery>")
        for r in image_runs.values():
            for f in r["failures"]:
                t = tasks[f["task_id"]]
                parts.append(f'<div class=tile><img loading=lazy src="../{_esc(t["image"])}" alt="task image">'
                             f'<div><b>{_esc(r["model"])}</b> · {_esc(t["qtype"])}<br>{_esc(t["text"])}<br>'
                             f'expected <span class=ok>{_esc(t["answer"])}</span> · got <span class=bad>{_esc(f["parsed"])}</span>'
                             f' <span class=note>{_esc(f["reason"] or "")}</span></div></div>')
        parts.append("</div>")

    parts.append('<p style="margin-top:30px"><a href="tasks.html">Browse all tasks and answers →</a> · '
                 '<a href="details.json">Download complete run data (JSON) →</a></p></main>')
    page = f"<!doctype html><html><head><meta charset=utf-8><title>BlindSpot report</title><style>{CSS}</style></head><body>{''.join(parts)}</body></html>"
    (out / "index.html").write_text(page, encoding="utf-8")
    _build_task_browser(run_dir, tasks, metrics, out)
    return out / "index.html"


def _build_task_browser(run_dir: Path, tasks: dict, metrics: dict, out: Path):
    answers = defaultdict(lambda: defaultdict(list))
    # Preserve every result line, including retries for the same task.
    for path in sorted((run_dir / "results").glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    answers[rec["task_id"]][path.stem].append(rec)

    tiles = []
    for task in tasks.values():
        result_data = answers.get(task["task_id"], {})
        model_lines = "".join(
            f"<li><b>{_esc(key)}</b>: " + "; ".join(
                f"<span class={'ok' if result.get('correct') else 'bad'}>"
                f"{_esc(result.get('parsed') if result.get('parsed') is not None else result.get('error') or 'no parsed answer')}</span>"
                for result in records
            ) + "</li>"
            for key, records in result_data.items()
        )
        diff = ", ".join(f"{key}={value}" for key, value in task["difficulty"].items())
        details = _esc(json.dumps({"task": task, "results": result_data}, indent=2,
                                  ensure_ascii=False, default=str))
        tiles.append(
            f'<div class=tile data-family="{_esc(task["family"])}" data-qtype="{_esc(task["qtype"])}">'
            f'<img loading=lazy src="../{_esc(task["image"])}" alt="task image"><div>'
            f'<b>{_esc(task["task_id"])}</b><br>{_esc(task["text"])}<br>expected answer: <b>{_esc(task["answer"])}</b>'
            f'{" ± " + _esc(task["tolerance"]) if task["answer_type"] == "number" and task["answerable"] else ""}'
            f'<br><span class=note>skills: {_esc(", ".join(task["skills"]))}<br>{_esc(diff)}</span>'
            f'<ul>{model_lines}</ul><details><summary>All task and model response fields</summary>'
            f'<pre>{details}</pre></details></div></div>'
        )

    families = sorted({task["family"] for task in tasks.values()})
    options = "".join(f"<option>{_esc(family)}</option>" for family in families)
    scene_details = []
    for path in sorted((run_dir / "scenes").glob("*/scene.json")):
        payload = {"scene": json.loads(path.read_text(encoding="utf-8"))}
        validation_path = path.parent / "validation.json"
        if validation_path.exists():
            payload["validation"] = json.loads(validation_path.read_text(encoding="utf-8"))
        scene_details.append(
            f'<details><summary>{_esc(path.parent.name)}: full scene and validation data</summary>'
            f'<pre>{_esc(json.dumps(payload, indent=2, ensure_ascii=False, default=str))}</pre></details>'
        )
    rejected_path = run_dir / "rejected.jsonl"
    rejected = ([json.loads(line) for line in rejected_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if rejected_path.exists() else [])
    scene_details.append(
        f'<details><summary>Rejected scenes and questions ({len(rejected)})</summary>'
        f'<pre>{_esc(json.dumps(rejected, indent=2, ensure_ascii=False, default=str))}</pre></details>'
    )
    script = """<script>
const f=document.getElementById('fam'),q=document.getElementById('q');
function apply(){const fv=f.value,qv=q.value.toLowerCase();document.querySelectorAll('.tile').forEach(el=>{
el.style.display=(!fv||el.dataset.family===fv)&&(!qv||el.textContent.toLowerCase().includes(qv))?'':'none'})}
f.onchange=apply;q.oninput=apply;</script>"""
    page = (
        f"<!doctype html><html><head><meta charset=utf-8><title>BlindSpot run details</title><style>{CSS}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:600px;overflow:auto;background:#f1f3f6;padding:10px}"
        "details{margin:10px 0;background:#fff;padding:10px;border:1px solid #e2e5ea;border-radius:6px}"
        f"</style></head><body><header><h1>Task and run details</h1><p>All {len(tasks)} tasks · "
        "<a href='details.json'>download complete run data (JSON)</a></p></header><main>"
        f"<div class=filters><select id=fam><option value=''>all families</option>{options}</select>"
        "<input id=q placeholder='search text, qtype, answer…' size=40></div>"
        f"<h2>Scene ground truth and validation</h2>{''.join(scene_details)}"
        f"<h2>Every task and model result</h2><div class=gallery>{''.join(tiles)}</div>"
        f"<p><a href='index.html'>← report</a></p></main>{script}</body></html>"
    )
    (out / "tasks.html").write_text(page, encoding="utf-8")

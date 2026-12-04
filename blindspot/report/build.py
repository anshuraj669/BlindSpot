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


FAMILY_LABELS = {
    "gauges": "Industrial gauges", "charts": "Business charts",
    "tables": "Invoices and tables", "shelves": "Shop shelves",
    "gridmaps": "Warehouse maps", "diagrams": "Network diagrams",
}


def _family_label(name: str) -> str:
    return FAMILY_LABELS.get(name, name.replace("_", " ").title())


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


GLASS_CSS = """
:root{color-scheme:light;--bg1:#777f89;--bg2:#c7cbd2;--card:rgba(255,255,255,.62);--card-border:rgba(255,255,255,.86);--text:#292d34;--muted:#646c77;--accent:#7768b4;--ok:#238760;--bad:#bf555b;--radius:18px;--shadow:0 13px 36px rgba(59,65,75,.12)}
*{box-sizing:border-box}
body{font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;min-height:100vh;padding:22px;background:radial-gradient(ellipse at 12% 18%,rgba(255,255,255,.96),transparent 38%),radial-gradient(ellipse at 88% 14%,rgba(255,255,255,.86),transparent 32%),radial-gradient(ellipse at 50% 100%,rgba(211,218,228,.92),transparent 44%),linear-gradient(135deg,#777f89,#c7cbd2 46%,#747e89);color:var(--text);background-attachment:fixed}
.report-shell{width:min(1320px,calc(100% - 8px));min-height:calc(100vh - 44px);margin:0 auto;padding:0 34px 22px;border:1px solid rgba(255,255,255,.82);border-radius:28px;background:linear-gradient(135deg,rgba(255,255,255,.74),rgba(245,247,250,.52));box-shadow:0 30px 90px rgba(36,43,53,.24),inset 0 1px rgba(255,255,255,.95);backdrop-filter:blur(25px);-webkit-backdrop-filter:blur(25px)}
.report-shell>header{background:transparent;border:0;border-bottom:1px solid rgba(87,97,112,.15);border-radius:0;padding:20px 3px 16px;box-shadow:none;backdrop-filter:none;-webkit-backdrop-filter:none;max-width:none;margin:0 auto 0;width:100%}
.report-shell>header h1{margin:5px 0 0;color:#30343c;font-size:clamp(26px,3.2vw,36px);font-weight:620;letter-spacing:-.04em}.report-shell>header p{margin:5px 0 0;color:#717985;font-size:13px}.report-kicker{color:#776aa8;font-size:9px;font-weight:700;letter-spacing:.16em;text-transform:uppercase}
main.report-content{max-width:none;margin:0;padding:22px 0 24px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px;margin:16px 0}
.card,section.chart{background:linear-gradient(145deg,rgba(239,222,210,.14),rgba(196,180,170,.075));border:1px solid var(--card-border);border-radius:21px;padding:16px 18px;margin:14px 0;box-shadow:0 17px 45px rgba(0,0,0,.12),inset 0 1px rgba(255,255,255,.09);backdrop-filter:blur(22px);-webkit-backdrop-filter:blur(22px);overflow-x:auto}
.card .big{font-size:28px;font-weight:650}.card .sub{color:var(--muted);font-size:13px}
h2{margin-top:32px}h3{margin:0 0 6px;font-size:16px}
.legend{margin-bottom:8px}.key{margin-right:14px;font-size:12px;color:var(--muted)}.key i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:5px;vertical-align:-2px}
svg .lbl{font-size:12px;fill:#414752}svg .tick{font-size:11px;fill:#737c87}svg .val{font-size:11px;fill:#414752}
table{border-collapse:collapse;width:100%;background:rgba(255,255,255,.44);font-size:13px;border-radius:12px;overflow:hidden}td,th{border:1px solid rgba(101,110,123,.13);padding:9px 11px;text-align:left;vertical-align:top}
th{background:rgba(255,255,255,.62);color:#464c56;font-size:11px;letter-spacing:.03em}.ok{color:var(--ok);font-weight:650}.bad{color:var(--bad);font-weight:650}.note{color:var(--muted);font-size:12px;margin:3px 0 9px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--card-border);border-radius:12px;overflow:hidden;font-size:13px}
.tile img{width:100%;display:block;background:#0d1526}.tile div{padding:8px 10px}
.filters{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0 18px}.filters select,.filters input{min-width:220px;height:44px;margin:0;padding:0 14px;border:1px solid rgba(119,104,180,.24);border-radius:12px;color:#30343b;background:rgba(255,255,255,.78);box-shadow:0 5px 16px rgba(59,65,75,.08),inset 0 1px rgba(255,255,255,.92);font:inherit;transition:border-color .16s,box-shadow .16s,background .16s}.filters select{width:auto}.filters input{flex:1}.filters select:focus,.filters input:focus{outline:none;border-color:rgba(119,104,180,.68);background:#fff;box-shadow:0 0 0 4px rgba(119,104,180,.12),0 6px 18px rgba(59,65,75,.1)}.filters input::placeholder{color:#747b86;opacity:1}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:600px;overflow:auto;background:rgba(0,0,0,.25);padding:10px;border:1px solid var(--card-border);border-radius:8px}
details{margin:10px 0;background:var(--card);padding:10px;border:1px solid var(--card-border);border-radius:6px}
a{color:var(--accent)}.muted{color:var(--muted);font-size:14px}
.report-actions{display:flex;flex-wrap:wrap;gap:10px;margin:24px 0 4px}.report-button{display:inline-flex;align-items:center;justify-content:center;gap:8px;min-height:42px;padding:0 16px;border:1px solid rgba(255,255,255,.9);border-radius:12px;color:#3e365f!important;background:linear-gradient(120deg,rgba(225,218,250,.96),rgba(255,255,255,.92));box-shadow:0 6px 18px rgba(83,75,117,.13),inset 0 1px rgba(255,255,255,.95);font-size:12px;font-weight:700;text-decoration:none;transition:transform .15s,box-shadow .15s,background .15s}.report-button:hover{transform:translateY(-1px);background:#fff;box-shadow:0 9px 22px rgba(83,75,117,.2);text-decoration:none}.report-button.primary{color:#fff!important;border-color:rgba(255,255,255,.72);background:linear-gradient(120deg,#8d7bc6,#a292d8);box-shadow:0 7px 20px rgba(119,104,180,.25),inset 0 1px rgba(255,255,255,.35)}.report-button.primary:hover{background:linear-gradient(120deg,#7966b7,#9382cb)}
/* web ui: form controls, status, output, spinner, family chips */
label{display:block;font-weight:500;margin:16px 0 6px;color:var(--text)}
input[type="number"],select{font:inherit;width:100%;padding:11px 14px;border:1px solid var(--card-border);border-radius:10px;background:rgba(0,0,0,.25);color:var(--text);transition:border-color .15s,box-shadow .15s}
input[type="number"]:focus,select:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(90,162,255,.15)}
.btn{font:inherit;font-weight:600;background:linear-gradient(135deg,var(--accent),#7c6cff);color:#fff;border:0;border-radius:10px;padding:13px 24px;margin-top:20px;cursor:pointer;width:100%;transition:filter .15s}
.btn:hover:not(:disabled){filter:brightness(1.1)}
.btn:disabled{opacity:.5;cursor:wait}
.status{padding:12px 14px;border-radius:10px;font-size:14px;display:flex;align-items:center;gap:10px;background:var(--card);border:1px solid var(--card-border);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);margin:14px 0}
.status .dot{width:8px;height:8px;border-radius:50%;background:currentColor;flex-shrink:0}
.status.ok{color:#2ee0a0;background:rgba(46,224,160,.12);border-color:rgba(46,224,160,.3)}
.status.err{color:#ff7a72;background:rgba(255,122,114,.12);border-color:rgba(255,122,114,.3)}
.status.warn{color:#f0a050;background:rgba(240,160,80,.12);border-color:rgba(240,160,80,.3)}
.output{margin-top:16px;padding:14px;border-radius:10px;background:var(--card);border:1px solid var(--card-border);font-size:13px;line-height:1.6;white-space:pre-wrap;min-height:48px;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
.output a{color:var(--accent);text-decoration:none;font-weight:500}
.output a:hover{text-decoration:underline}
.spinner{width:18px;height:18px;border:2.5px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin .8s linear infinite;display:inline-block;vertical-align:middle;margin-right:8px}
@keyframes spin{to{transform:rotate(360deg)}}
.families-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:10px;margin-top:12px}
.family-pill{background:var(--card);border:1px solid var(--card-border);border-radius:10px;padding:10px 12px;text-align:center;font-size:13px;font-weight:500;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
.family-pill span{font-weight:400;font-size:12px;color:var(--muted)}
@media(max-width:760px){body{padding:12px}.report-shell{width:100%;min-height:calc(100vh - 24px);padding:0 20px 18px;border-radius:24px}main.report-content{padding:18px 0}.cards{grid-template-columns:repeat(auto-fill,minmax(190px,1fr))}.gallery{grid-template-columns:repeat(auto-fill,minmax(240px,1fr))}}
@media(max-width:480px){body{padding:0}.report-shell{min-height:100vh;padding:0 14px 16px;border:0;border-radius:0}.report-shell>header{padding-top:17px}.report-shell>header h1{font-size:25px}main.report-content{padding-top:15px}td,th{padding:7px 8px;font-size:11px}.cards{grid-template-columns:1fr}.gallery{grid-template-columns:1fr}.filters select,.filters input{width:100%;margin:4px 0}}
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
    parts = ["<div class=report-shell><header><span class=report-kicker>BLINDSPOT / EVALUATION</span><h1>Your vision model report</h1>"
             f"<p>A plain-language summary of how the model handled {metrics['n_tasks']} picture questions "
             f"across {len(manifest['families'])} types of images.</p></header><main class=report-content>"]

    # headline cards
    parts.append('<div class="cards">')
    for r in image_runs.values():
        o = r["overall"]
        score_label = f'{o["acc"]:.0%}' if o["acc"] is not None else "No score yet"
        extra = ""
        if r.get("text_only_acc") is not None and r["model"] not in BASELINES:
            extra = f"<br>Without the picture: {r['text_only_acc']:.0%} of questions were still answered correctly"
        parts.append(f'<div class="card"><div class="sub">{_esc(r["model"])}</div>'
                     f'<div class="big">{score_label}</div>'
                     f'<div class="sub">Answered {o["correct"]} of {o["n"]} questions correctly'
                     f'{extra}</div></div>')
    parts.append("</div>")
    if not image_runs:
        parts.append("<p>No model results are available yet. Run an evaluation from the BlindSpot app to see how a model performs.</p>")

    parts.append("<p class=note>Percentages show how often the model answered correctly. A higher score means more questions answered correctly; a small run is a useful first look, not a final verdict.</p>")

    # dataset validation
    dc = manifest["dataset_checks"]
    parts.append("<h2>About this test</h2><p class=note>Each question has a known answer. We check that the picture shows the right information and leave out unclear questions.</p>")
    parts.append(f"<div class=cards><div class=card><div class=big>{manifest['counts']['tasks']}</div>"
                 f"<div class=sub>picture questions included</div></div>"
                 f"<div class=card><div class=big>{manifest['counts']['scenes']}</div>"
                 f"<div class=sub>pictures created</div></div>"
                 f"<div class=card><div class=big>{manifest['counts']['rejections']}</div>"
                 f"<div class=sub>unclear pictures or questions skipped</div></div></div>")
    rows = "".join(f"<tr><td>{_esc(b['family'])}/{_esc(b['qtype'])}</td><td>{b['n']}</td><td>{_esc(b['most_common'])}</td>"
                   f"<td>{b['share']:.0%}</td><td class={'ok' if b['ok'] else 'bad'}>{'ok' if b['ok'] else 'imbalanced'}</td></tr>"
                   for b in dc["answer_balance"])
    parts.append("<details class=advanced><summary>Optional: answer balance details</summary>"
                 "<p class=note>This check helps make sure the test does not favor one answer.</p>"
                 f"<table><tr><th>Picture type / question</th><th>Questions</th><th>Most common answer</th><th>Share</th><th>Check</th></tr>{rows}</table></details>")

    if image_runs:
        def keys(field):
            ks = set()
            for r in image_runs.values():
                ks |= set(r[field])
            return sorted(ks)

        parts.append("<h2>Results by picture type</h2><p class=note>These bars show the share of questions answered correctly for each kind of picture. Longer bars mean stronger results.</p>")
        family_keys = keys("by_family")
        family_series = _series(image_runs, "by_family", family_keys)
        family_labels = [_family_label(k) for k in family_keys]
        parts.append(_bars("Questions answered correctly", family_labels, family_series))

        # abstention + consistency table
        rows = ""
        for r in image_runs.values():
            a = r["abstention"]
            c = r.get("consistency")
            fmt = lambda x: "–" if x is None else f"{x:.0%}"  # noqa: E731
            rows += (f"<tr><td>{_esc(r['model'])}</td><td>{a['unanswerable_n']}</td><td>{fmt(a['correctly_abstained'])}</td>"
                     f"<td>{fmt(a['false_abstain_rate'])}</td><td>{fmt(c['all_correct']) if c else '–'}</td>"
                     f"<td>{fmt(c['inconsistent']) if c else '–'}</td><td>{r['parse_failures']}</td></tr>")
        parts.append("<h2>When the picture does not show enough</h2><p class=note>Some questions hide the answer on purpose. The safest response is to say there is not enough information.</p>"
                     "<table><tr><th>Model</th><th>Questions missing clues</th><th>Said “not enough information”</th>"
                     "<th>Could not answer when clues were visible</th><th>Got every picture style right</th>"
                     "<th>Changed answer between picture styles</th><th>Replies outside the requested answer format</th></tr>" + rows + "</table>")

        if text_runs:
            rows = ""
            for r in text_runs.values():
                rows += (f"<tr><td>{_esc(r['model'])}</td><td>{(r['answerable_acc'] or 0):.1%}</td>"
                         f"<td>{len(r['guessable_tasks'])}</td></tr>")
            parts.append("<h2>Could it answer from the question alone?</h2><p class=note>We also tried the same questions without showing the pictures. A high score here may mean some answers can be guessed from the wording.</p>"
                         "<table><tr><th>Model</th><th>Correct without seeing pictures</th><th>Questions it guessed correctly</th></tr>" + rows + "</table>")

        # Include every failure for every evaluated model; the task browser also
        # shows successful answers and complete raw records.
        parts.append("<h2>Questions the model missed</h2><p class=note>Examples show the picture, the question, the expected answer, and the model’s answer.</p><div class=gallery>")
        for r in image_runs.values():
            for f in r["failures"]:
                t = tasks[f["task_id"]]
                parts.append(f'<div class=tile><img loading=lazy src="../{_esc(t["image"])}" alt="Example picture">'
                             f'<div><b>{_esc(r["model"])}</b> · {_esc(_family_label(t["family"]))}<br>'
                             f'{_esc(t["text"])}<br>Expected answer: <span class=ok>{_esc(t["answer"])}</span><br>'
                             f'Model answer: <span class=bad>{_esc(f["parsed"])}</span></div></div>')
        parts.append("</div>")

    parts.append('<div class="report-actions"><a class="report-button primary" href="tasks.html">Browse all questions and answers <span aria-hidden="true">→</span></a>'
                 '<a class="report-button" href="details.json">Download detailed data <span aria-hidden="true">↓</span></a></div></main></div>')
    page = f"<!doctype html><html><head><meta charset=utf-8><title>BlindSpot report</title><style>{GLASS_CSS}</style></head><body>{''.join(parts)}</body></html>"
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
                f"{_esc(result.get('parsed') if result.get('parsed') is not None else result.get('error') or 'No answer captured')}</span>"
                for result in records
            ) + "</li>"
            for key, records in result_data.items()
        )
        details = _esc(json.dumps({"task": task, "results": result_data}, indent=2,
                                  ensure_ascii=False, default=str))
        tiles.append(
            f'<div class=tile data-family="{_esc(task["family"])}" data-qtype="{_esc(task["qtype"])}">'
            f'<img loading=lazy src="../{_esc(task["image"])}" alt="task image"><div>'
            f'<span class=note>{_esc(_family_label(task["family"]))}</span><br>'
            f'<b>Question:</b> {_esc(task["text"])}<br><b>Expected answer:</b> {_esc(task["answer"])}'
            f'{" ± " + _esc(task["tolerance"]) if task["answer_type"] == "number" and task["answerable"] else ""}'
            f'<ul>{model_lines}</ul><details><summary>Optional technical details</summary>'
            f'<pre>{details}</pre></details></div></div>'
        )

    families = sorted({task["family"] for task in tasks.values()})
    options = "".join(f"<option value='{_esc(family)}'>{_esc(_family_label(family))}</option>" for family in families)
    scene_details = []
    for path in sorted((run_dir / "scenes").glob("*/scene.json")):
        payload = {"scene": json.loads(path.read_text(encoding="utf-8"))}
        validation_path = path.parent / "validation.json"
        if validation_path.exists():
            payload["validation"] = json.loads(validation_path.read_text(encoding="utf-8"))
        scene_details.append(
            f'<details><summary>Picture set {_esc(path.parent.name.split("-")[-1])}: image-check details</summary>'
            f'<pre>{_esc(json.dumps(payload, indent=2, ensure_ascii=False, default=str))}</pre></details>'
        )
    rejected_path = run_dir / "rejected.jsonl"
    rejected = ([json.loads(line) for line in rejected_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if rejected_path.exists() else [])
    scene_details.append(
        f'<details><summary>Skipped picture questions ({len(rejected)})</summary>'
        f'<pre>{_esc(json.dumps(rejected, indent=2, ensure_ascii=False, default=str))}</pre></details>'
    )
    script = """<script>
const f=document.getElementById('fam'),q=document.getElementById('q');
function apply(){const fv=f.value,qv=q.value.toLowerCase();document.querySelectorAll('.tile').forEach(el=>{
el.style.display=(!fv||el.dataset.family===fv)&&(!qv||el.textContent.toLowerCase().includes(qv))?'':'none'})}
f.onchange=apply;q.oninput=apply;</script>"""
    page = (
        f"<!doctype html><html><head><meta charset=utf-8><title>Questions from your vision test</title><style>{GLASS_CSS}"
        f"</style></head><body><div class=report-shell><header><span class=report-kicker>BLINDSPOT / QUESTIONS</span><h1>Questions from your test</h1><p>Review the picture questions, expected answers, and model responses.</p></header><main class=report-content>"
        f"<div class=filters><select id=fam><option value=''>All picture types</option>{options}</select>"
        "<input id=q placeholder='Search questions or answers…' size=40></div>"
        f"<details class=advanced><summary>Optional: how the pictures were checked</summary>{''.join(scene_details)}</details>"
        f"<h2>Picture questions and model answers</h2><div class=gallery>{''.join(tiles)}</div>"
        f"<div class=report-actions><a class='report-button primary' href='index.html'><span aria-hidden='true'>←</span> Back to report</a><a class=report-button href='details.json'>Download detailed data <span aria-hidden='true'>↓</span></a></div></main></div>{script}</body></html>"
    )
    (out / "tasks.html").write_text(page, encoding="utf-8")

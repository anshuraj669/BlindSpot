"""Turn a run directory (tasks + results) into metrics and an HTML report.

Writes <run>/report/summary.json, index.html (findings) and tasks.html (task browser).
"""

from __future__ import annotations

import html
import json
import math
from collections import defaultdict
from pathlib import Path

from blindspot.core.generate import load_tasks
from blindspot.eval.runner import load_results
from blindspot.report import analysis

BASELINES = {"random-baseline", "oracle"}
PALETTE = ["#2a6fdb", "#e0782b", "#1a9e77", "#9b59b6", "#c0392b", "#7f8c8d"]


# ------------------------------------------------------------------ metrics
MIN_N = 10   # groups with fewer scored tasks are shown faded and left out of the key findings


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float] | tuple[None, None]:
    """95% Wilson score interval for a proportion; stays sensible at 0%, 100% and small n."""
    if not n:
        return None, None
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def _acc(recs):
    n = len(recs)
    c = sum(1 for r in recs if r["correct"])
    lo, hi = wilson(c, n)
    return {"n": n, "correct": c, "acc": round(c / n, 4) if n else None, "lo": lo, "hi": hi}


def _pct_ci(a: dict) -> str:
    """'45% (38–52%)', or '–' when there is nothing scored."""
    if not a or a.get("acc") is None:
        return "–"
    return (f'{a["acc"]:.0%} ({a["lo"] * 100:.0f}–{a["hi"] * 100:.0f}%)' if a.get("lo") is not None
            else f'{a["acc"]:.0%}')


PROBE_SUFFIXES = ("__style1", "__style2", "__grounding")


def _split_probe(stem: str) -> tuple[str, str | None]:
    """'qwen__style1' -> ('qwen', 'style1'); probes are extra passes attached to a model's main run."""
    for suf in PROBE_SUFFIXES:
        if stem.endswith(suf):
            return stem[: -len(suf)], suf[2:]
    return stem, None


def compute(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    tasks = {t["task_id"]: t for t in load_tasks(run_dir)}
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    runs, probes = {}, defaultdict(dict)
    for path in sorted((run_dir / "results").glob("*.jsonl")):
        recs = list(load_results(path).values())
        if not recs:
            continue
        base, probe = _split_probe(path.stem)
        if probe:
            probes[base][probe] = recs
            continue
        text_only = path.stem.endswith("__text-only")
        model = recs[0]["model"]
        runs[path.stem] = _run_metrics(model, text_only, recs, tasks, manifest)
    # vision gap: same model, with vs without the image
    for key, r in runs.items():
        if r["text_only"]:
            img_key = key.removesuffix("__text-only")
            if img_key in runs:
                runs[img_key]["text_only_acc"] = r["answerable_acc"]
    # reworded prompts and grounding, attached to the model's main run
    for key, found in probes.items():
        if key not in runs:
            continue
        r = runs[key]
        base = {t: rec for t, rec in r.pop("_scored_by_id").items() if tasks[t]["variant"] == 0}
        styles = {int(p[-1]): {x["task_id"]: x for x in recs if not x.get("error") and x["task_id"] in tasks}
                  for p, recs in found.items() if p.startswith("style")}
        r["robustness"] = analysis.robustness(base, styles)
        if "grounding" in found:
            r["grounding"] = analysis.grounding([x for x in found["grounding"] if not x.get("error")])
    for r in runs.values():
        r.pop("_scored_by_id", None)
    return {"runs": runs, "n_tasks": len(tasks)}


def _run_metrics(model, text_only, recs, tasks, manifest=None) -> dict:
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
    else:
        m["failure_analysis"] = analysis.failure_analysis(scored)
        m["breaking_points"] = analysis.breaking_points(m["by_axis"], manifest or {}, MIN_N)
        m["style_flips"] = analysis.style_flips(scored)
        m["_scored_by_id"] = {r["task_id"]: r for r in scored}   # for the probes; removed in compute()
    return m


# --------------------------------------------------------------------- html
def _esc(x) -> str:
    return html.escape(str(x))


def _ans(x) -> str:
    """An answer for display: yes/no instead of True/False."""
    return _esc("yes" if x is True else "no" if x is False else x)


FAMILY_LABELS = {
    "gauges": "Industrial gauges", "charts": "Business charts",
    "tables": "Invoices and tables", "shelves": "Shop shelves",
    "gridmaps": "Warehouse maps", "diagrams": "Network diagrams", "receipts": "Scanned receipts",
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
    w = label_w + plot_w + 110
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
            acc, n, lo, hi = v
            bw = max(1.5, plot_w * acc)
            few = n < MIN_N
            ci = f" (95% range {lo:.0%}–{hi:.0%})" if lo is not None else ""
            mid = y + (bar_h - 3) / 2
            out.append(f'<rect x="{label_w}" y="{y}" width="{bw:.1f}" height="{bar_h - 3}" rx="2" '
                       f'fill="{PALETTE[si % len(PALETTE)]}"{" fill-opacity=.35" if few else ""}>'
                       f'<title>{_esc(name)}: {acc:.1%}{ci}, {n} questions</title></rect>')
            if lo is not None:   # 95% range as a whisker through the bar
                x1, x2 = label_w + plot_w * lo, label_w + plot_w * hi
                out.append(f'<line x1="{x1:.1f}" x2="{x2:.1f}" y1="{mid:.1f}" y2="{mid:.1f}" class="ci"/>'
                           f'<line x1="{x1:.1f}" x2="{x1:.1f}" y1="{mid - 3:.1f}" y2="{mid + 3:.1f}" class="ci"/>'
                           f'<line x1="{x2:.1f}" x2="{x2:.1f}" y1="{mid - 3:.1f}" y2="{mid + 3:.1f}" class="ci"/>')
            label_x = label_w + plot_w * max(acc, hi if hi is not None else acc) + 4
            out.append(f'<text x="{label_x:.1f}" y="{y + bar_h / 2}" class="val{" few" if few else ""}" '
                       f'dominant-baseline="middle">{acc:.0%} · n={n}</text>')
    out.append("</svg>")
    legend = "".join(f'<span class="key"><i style="background:{PALETTE[i % len(PALETTE)]}"></i>{_esc(n)}</span>'
                     for i, n in enumerate(names))
    return (f'<section class="chart"><h3>{_esc(title)}</h3><div class="legend">{legend}</div>'
            f'{"<p class=note>" + _esc(note) + "</p>" if note else ""}{"".join(out)}</section>')


def _series(runs: dict, field: str, keys: list[str]) -> dict:
    def point(a):
        return (a["acc"], a["n"], a.get("lo"), a.get("hi")) if a and a["n"] else None
    return {r["model"]: [point(r[field].get(k)) for k in keys] for r in runs.values()}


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
svg .lbl{font-size:12px;fill:#414752}svg .tick{font-size:11px;fill:#737c87}svg .val{font-size:11px;fill:#414752}svg .val.few{fill:#9aa1ab}tr.few td{color:#9aa1ab}svg .ci{stroke:#2b2f36;stroke-width:1.2;opacity:.55}
.minis{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}.mini{background:rgba(255,255,255,.55);border:1px solid var(--card-border);border-radius:14px;padding:10px 12px}.mini h4{margin:0 0 4px;font-size:13px;font-weight:650}
.tile.pair .pics{display:grid;grid-template-columns:1fr 1fr;gap:4px;background:#0d1526}.tile.pair figure{margin:0}.tile.pair img{height:150px;object-fit:contain}.tile.pair figcaption{padding:4px 6px;background:var(--card);font-size:12px}
.tile.picture ol{margin:6px 0 0;padding-left:20px}.tile.picture li.q{padding:8px 0;border-top:1px solid rgba(101,110,123,.14)}.tile.picture li.q:first-child{border-top:0}.tile.picture .qa{display:block;margin-top:2px;font-size:12.5px}.tile.picture li.q ul{margin:4px 0 0;padding-left:16px;font-size:12.5px}.tile.picture details{margin:6px 0 0;padding:6px 8px;font-size:12px}
.tile.missed ol{margin:6px 0 0;padding-left:20px}.tile.missed li{padding:7px 0;border-top:1px solid rgba(101,110,123,.14)}.tile.missed li:first-child{border-top:0}.tile.missed .qa{display:block;margin-top:2px;font-size:12.5px}
.findings{background:linear-gradient(135deg,rgba(255,255,255,.82),rgba(236,232,250,.66));border:1px solid var(--card-border);border-radius:21px;padding:18px 22px;margin:18px 0 6px;box-shadow:0 17px 45px rgba(0,0,0,.1)}.findings h2{margin:0 0 4px;font-size:19px}.findings ul{margin:8px 0 0;padding-left:20px}.findings li{margin:6px 0}.findings .model{font-weight:700}.ci-note{color:var(--muted);font-size:12px}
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


SKILL_LABELS = {
    "reasoning.zone": "alarm zones (is the needle in the red?)", "perception.multi_object": "several objects at once",
    "perception.arrow_direction": "arrow direction", "perception.empty_space": "spotting empty slots",
    "spatial.grid_coordinates": "grid coordinates", "perception.line_tracing": "following lines",
    "reasoning.unit_conversion": "unit conversion", "abstention": "saying “unknown” when the answer is hidden",
    "reasoning.existence": "whether something exists", "spatial.path_planning": "route planning",
    "reasoning.arithmetic": "arithmetic on values read from the image", "spatial.connectivity": "what connects to what",
    "counting": "counting", "perception.legend_matching": "matching colours to the legend",
    "perception.ocr_table": "reading table cells", "reasoning.threshold": "above/below a limit",
    "perception.read_value": "reading values", "reasoning.lookup": "looking up a value",
    "reasoning.comparison": "comparing values", "perception.axis_interpolation": "reading between axis ticks",
    "perception.ocr_label": "reading text labels", "reasoning.misleading_axis": "noticing a truncated axis",
    "reasoning.proportion": "proportions",
}


def _skill_label(skill: str) -> str:
    return SKILL_LABELS.get(skill, skill.split(".")[-1].replace("_", " "))


def _key_findings(image_runs: dict) -> list[str]:
    """Plain-language headline findings per real model (baselines are used only for comparison).
    Only groups with at least MIN_N scored tasks are used, so a single answer can't make a headline."""
    random_acc = next((r["overall"]["acc"] for r in image_runs.values() if r["model"] == "random-baseline"), None)
    out = []
    for r in image_runs.values():
        if r["model"] in BASELINES or not r["overall"]["n"]:
            continue
        o, bits = r["overall"], []
        line = f'<span class=model>{_esc(r["model"])}</span> answered <b>{_pct_ci(o)}</b> of {o["n"]} questions correctly'
        if random_acc is not None:
            line += f" (random guessing: {random_acc:.0%})"
        fams = [(k, a) for k, a in r["by_family"].items() if a["n"] >= MIN_N]
        if len(fams) >= 2:
            worst, best = min(fams, key=lambda x: x[1]["acc"]), max(fams, key=lambda x: x[1]["acc"])
            bits.append(f'weakest on <b>{_esc(_family_label(worst[0]).lower())}</b> at {_pct_ci(worst[1])}, '
                        f'strongest on {_esc(_family_label(best[0]).lower())} at {_pct_ci(best[1])}')
        skills = [(k, a) for k, a in r["by_skill"].items() if a["n"] >= MIN_N and k != "abstention"]
        if skills:
            k, a = min(skills, key=lambda x: x[1]["acc"])
            bits.append(f'its hardest skill is <b>{_esc(_skill_label(k))}</b> at {_pct_ci(a)} over {a["n"]} questions')
        ab = r["abstention"]
        if ab["unanswerable_n"] >= 5 and ab["correctly_abstained"] is not None:
            guessed = 1 - ab["correctly_abstained"]
            bits.append(f'when the answer was hidden, it <b>guessed instead of saying “unknown” {guessed:.0%}</b> '
                        f'of the time ({ab["unanswerable_n"]} questions)')
        if r.get("text_only_acc") is not None:
            bits.append(f'without the picture it scored {r["text_only_acc"]:.0%}, so the questions need the image'
                        if r["text_only_acc"] < (o["acc"] or 0) - 0.1 else
                        f'without the picture it still scored {r["text_only_acc"]:.0%}: some questions may be guessable')
        out.append(line + ("; " + "; ".join(bits) if bits else "") + ".")
        out += [f'<span class=model>{_esc(r["model"])}</span>: {x}' for x in _deeper_findings(r)]
    return out


def _deeper_findings(r: dict) -> list[str]:
    """Extra headline lines from the failure, breaking-point, style, wording and grounding analyses."""
    out = []
    fa = r.get("failure_analysis") or {}
    biased = [b for b in fa.get("bias", []) if b["same_direction"] >= 0.75 and abs(b["mean_error_pct_of_scale"]) >= 5]
    if biased:
        b = biased[0]
        fam, qtype = b["group"].split("/", 1)
        out.append(f'reads {_esc(_family_label(fam).lower())} ({_esc(qtype.replace("_", " "))}) '
                   f'<b>{"too high" if b["mean_error"] > 0 else "too low"} by {abs(b["mean_error"]):g} on average</b> '
                   f'({abs(b["mean_error_pct_of_scale"]):.0f}% of the scale, same direction in '
                   f'{b["same_direction"]:.0%} of {b["n"]} answers): a systematic misreading, not noise.')
    if fa.get("n_wrong"):
        near = fa["kinds"].get("near_miss", 0)
        far = fa["kinds"].get("far_miss", 0)
        if near + far >= MIN_N:
            out.append(f'of its wrong numbers, {near} were near misses and <b>{far} were far off</b>.')
    bps = [bp for bp in r.get("breaking_points", []) if bp["drop"] is not None and bp["drop"] >= 0.2]
    if bps:
        bp = bps[0]
        setting = _esc(AXIS_LABELS.get(bp["axis"], bp["axis"].replace("_", " ")))
        out.append(f'<b>breaking point</b>: on {_esc(_family_label(bp["family"]).lower())}, accuracy falls from '
                   f'{bp["from"][1]:.0%} ({setting}: {_esc(bp["from"][0])}) to {bp["to"][1]:.0%} '
                   f'({setting}: {_esc(bp["to"][0])}).')
    sf = r.get("style_flips")
    if sf and sf["items"] >= MIN_N and sf["flipped"]:
        out.append(f'on <b>{sf["rate"]:.0%}</b> of questions drawn in two styles, it was right on one picture and '
                   f'wrong on the other ({sf["flipped"]} of {sf["items"]}), although the data was identical.')
    rb = r.get("robustness")
    if rb and rb.get("compared", 0) >= MIN_N and rb.get("answer_changed") is not None:
        line = (f'rewording the question changed its answer <b>{rb["answer_changed"]:.0%}</b> of the time '
                f'({rb["compared"]} questions answered in every wording)')
        if rb.get("format_lost", 0) >= 0.05:
            line += f', and in {rb["format_lost"]:.0%} one wording got no usable answer at all'
        out.append(line + ".")
    g = r.get("grounding")
    if g and g["located"] >= MIN_N and g["looked_right"] is not None:
        out.append(f'asked where it looked, it pointed at the right place <b>{g["looked_right"]:.0%}</b> of the time; '
                   f'{g["wrong_answer_right_place"]} wrong answers came from looking in the right place '
                   f'(misreading), {g["right_answer_wrong_place"]} right answers from looking elsewhere.')
    return out


MIN_LINE_N = 5   # a model's line in a "where it breaks" chart needs >= 2 levels with this many questions

AXIS_LABELS = {
    "rotation": "rotation (degrees)", "degradation": "blur, noise and glare", "tick_density": "tick marks per step",
    "n_gauges": "gauges on the panel", "n_items": "items", "n_rows": "table rows", "n_nodes": "nodes",
    "grid_size": "grid size", "slots": "slots per shelf", "n_shelves": "shelves", "print_quality": "print quality",
}


def _model_colours(models) -> dict[str, str]:
    """One colour per model, the same in every chart (baselines are drawn grey)."""
    real = [m for m in models if m not in BASELINES]
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(real)}


def _merge_levels(have: list[str], new: list[str]) -> list[str]:
    """Both lists are in easiest -> hardest order; keep that order, missing nothing."""
    return new if set(have) <= set(new) else have + [lv for lv in new if lv not in have]


def _line_chart(title: str, levels: list[str], series: dict[str, list], w: int = 300, h: int = 170,
                colours: dict[str, str] | None = None) -> str:
    """Small line chart of accuracy (0-100%) across the levels of one difficulty setting, with 95% ranges."""
    left, right, top, bottom = 34, 12, 12, 30
    pw, ph = w - left - right, h - top - bottom
    xs = [left + (pw * i / max(1, len(levels) - 1) if len(levels) > 1 else pw / 2) for i in range(len(levels))]
    y = lambda v: top + ph * (1 - v)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="{_esc(title)}">']
    for p in (0, 0.5, 1):
        out.append(f'<line x1="{left}" x2="{w - right}" y1="{y(p):.1f}" y2="{y(p):.1f}" stroke="#e3e3e3"/>'
                   f'<text x="{left - 4}" y="{y(p):.1f}" class="tick" text-anchor="end" dominant-baseline="middle">'
                   f'{p:.0%}</text>')
    for i, lv in enumerate(levels):
        anchor = "start" if i == 0 and len(levels) > 1 else "end" if i == len(levels) - 1 and len(levels) > 1 else "middle"
        x = xs[i] - 4 if anchor == "start" else xs[i] + 4 if anchor == "end" else xs[i]
        out.append(f'<text x="{x:.1f}" y="{h - 10}" class="tick" text-anchor="{anchor}">{_esc(lv)}</text>')
    for si, (name, pts) in enumerate(series.items()):
        if name not in BASELINES and sum(1 for a in pts if a and a["n"] >= MIN_LINE_N) < 2:
            continue   # too few questions per level to draw a trend for this model
        colour = "#9aa1ab" if name in BASELINES else (colours or {}).get(name, PALETTE[si % len(PALETTE)])
        dash = ' stroke-dasharray="4 3"' if name in BASELINES else ""
        coords = [(xs[i], a) for i, a in enumerate(pts) if a]
        if len(coords) >= 2:
            path = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y(a['acc']):.1f}" for k, (x, a) in enumerate(coords))
            out.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2"{dash}/>')
        for x, a in coords:
            if a.get("lo") is not None and name not in BASELINES:
                out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y(a["lo"]):.1f}" y2="{y(a["hi"]):.1f}" '
                           f'stroke="{colour}" stroke-width="1.2" opacity=".45"/>')
            out.append(f'<circle cx="{x:.1f}" cy="{y(a["acc"]):.1f}" r="3.5" fill="{colour}"'
                       f'{" fill-opacity=.35" if a["n"] < MIN_N else ""}><title>{_esc(name)}: {a["acc"]:.0%} '
                       f'({a["correct"]}/{a["n"]})</title></circle>')
    out.append("</svg>")
    return f'<div class=mini><h4>{_esc(title)}</h4>{"".join(out)}</div>'


def _breaking_section(image_runs: dict) -> str:
    charts = {}
    for r in image_runs.values():
        for bp in r.get("breaking_points", []):
            key = (bp["family"], bp["axis"])
            c = charts.setdefault(key, {"levels": bp["levels"], "series": {}, "drop": None})
            c["levels"] = _merge_levels(c["levels"], bp["levels"])
            c["series"][r["model"]] = dict(zip(bp["levels"], bp["points"]))
            if r["model"] not in BASELINES and bp["drop"] is not None:
                c["drop"] = max(c["drop"] if c["drop"] is not None else -9, bp["drop"])
    if not charts:
        return ""
    colours = _model_colours(r["model"] for r in image_runs.values())
    ordered = sorted(charts.items(), key=lambda kv: -(kv[1]["drop"] if kv[1]["drop"] is not None else -9))
    html_charts = []
    for (fam, axis), c in ordered:
        series = {m: [pts.get(lv) for lv in c["levels"]] for m, pts in c["series"].items()}
        title = f"{_family_label(fam)}: {AXIS_LABELS.get(axis, axis.replace('_', ' '))}"
        html_charts.append(_line_chart(title, c["levels"], series, colours=colours))
    top, rest = html_charts[:6], html_charts[6:]
    more = (f"<details><summary>{len(rest)} more difficulty settings</summary><div class=minis>{''.join(rest)}</div>"
            "</details>") if rest else ""
    return ("<h2>Where it breaks</h2><p class=note>Accuracy at each level of a difficulty setting, easiest on the "
            "left. The steepest drops come first. Dashed grey is random guessing; faint points are based on fewer "
            f"than {MIN_N} questions. For a clean curve, generate with <code>--sweep AXIS</code>, which changes one "
            f"setting at a time.</p><div class=minis>{''.join(top)}</div>{more}")


def _why_wrong_section(image_runs: dict) -> str:
    parts = []
    for r in image_runs.values():
        fa = r.get("failure_analysis")
        if r["model"] in BASELINES or not fa or not fa["n_wrong"]:
            continue
        rows = "".join(f"<tr><td>{_esc(analysis.ERROR_LABELS.get(k, k))}</td><td>{n}</td>"
                       f"<td>{n / fa['n_wrong']:.0%}</td></tr>" for k, n in fa["kinds"].items())
        block = (f"<h3>{_esc(r['model'])}: {fa['n_wrong']} wrong answers</h3><table><tr><th>Kind of mistake</th>"
                 f"<th>Count</th><th>Share of mistakes</th></tr>{rows}</table>")
        biased = [b for b in fa["bias"] if b["same_direction"] >= 0.7 and abs(b["mean_error_pct_of_scale"]) >= 3]
        if biased:
            rows = "".join(
                f"<tr><td>{_esc(b['group'])}</td><td>{b['n']}</td>"
                f"<td class={'bad' if abs(b['mean_error_pct_of_scale']) >= 10 else ''}>"
                f"{'too high' if b['mean_error'] > 0 else 'too low'} by {abs(b['mean_error']):g} on average "
                f"({abs(b['mean_error_pct_of_scale']):.0f}% of the scale)</td><td>{b['same_direction']:.0%}</td></tr>"
                for b in biased)
            block += ("<p class=note>Systematic bias: numbers that are off in the <b>same direction</b> most of the "
                      "time, which points to a consistent misreading rather than noise.</p><table><tr>"
                      "<th>Picture type / question</th><th>Answers</th><th>Typical error</th>"
                      f"<th>Same direction</th></tr>{rows}</table>")
        if fa["confusions"]:
            rows = "".join(f"<tr><td>{_esc(c['expected'])}</td><td>{_esc(c['answered'])}</td><td>{c['n']}</td></tr>"
                           for c in fa["confusions"])
            block += ("<p class=note>Repeated confusions: the same wrong answer given in place of the same right one."
                      f"</p><table><tr><th>Right answer</th><th>Model said</th><th>Times</th></tr>{rows}</table>")
        yl = fa.get("yes_lean")
        if yl and abs(yl["said_yes"] - yl["truly_yes"]) >= 0.1:
            lean = "yes" if yl["said_yes"] > yl["truly_yes"] else "no"
            block += (f"<p class=note>Yes/no lean: it answered “yes” {yl['said_yes']:.0%} of the time when the true "
                      f"answer was “yes” {yl['truly_yes']:.0%} of the time, so it leans towards “{lean}”.</p>")
        parts.append(block)
    if not parts:
        return ""
    return ("<h2>Why it was wrong</h2><p class=note>Wrong answers sorted by kind. A near miss is a reading just outside "
            "the allowed error; a far miss is badly wrong. Bias and confusions show mistakes that repeat.</p>"
            + "".join(parts))


def _style_section(image_runs: dict) -> str:
    rows, tiles = "", []
    for r in image_runs.values():
        sf = r.get("style_flips")
        if r["model"] in BASELINES or not sf or not sf["items"]:
            continue
        rows += (f"<tr><td>{_esc(r['model'])}</td><td>{sf['items']}</td><td>{sf['flipped']}</td>"
                 f"<td>{sf['rate']:.0%}</td></tr>")
        for ex in sf["examples"][:6]:
            pics = "".join(
                f'<figure><img loading=lazy src="../{_esc(v["image"])}" alt="picture style {k + 1}">'
                f'<figcaption>Style {k + 1}: <span class={"ok" if v["correct"] else "bad"}>{_esc(v["parsed"])}'
                f'</span></figcaption></figure>' for k, v in enumerate(ex["variants"]))
            tiles.append(f'<div class="tile pair"><div class=pics>{pics}</div><div><b>{_esc(r["model"])}</b><br>'
                         f'{_esc(ex["question"])}<br>Right answer: <span class=ok>{_ans(ex["answer"])}</span></div></div>')
    if not rows:
        return ""
    return ("<h2>Same picture, different style</h2><p class=note>Each scene was drawn in more than one style: the "
            "same data with different colours and layout. A model that really reads the picture gives the same "
            "answer to both. These are the questions where it was right on one style and wrong on the other.</p>"
            "<table><tr><th>Model</th><th>Questions drawn in several styles</th><th>Right on one, wrong on another"
            f"</th><th>Share</th></tr>{rows}</table><div class=gallery>{''.join(tiles)}</div>")


def _robustness_section(image_runs: dict) -> str:
    rows = ""
    for r in image_runs.values():
        rb = r.get("robustness")
        if not rb:
            continue
        accs = " / ".join(f"{rb['accuracy_by_wording'][s]:.0%}" for s in sorted(rb["accuracy_by_wording"]))
        changed = "–" if rb.get("answer_changed") is None else f"{rb['answer_changed']:.0%} of {rb['compared']}"
        rows += (f"<tr><td>{_esc(r['model'])}</td><td>{rb['n']}</td><td>{accs}</td><td>{changed}</td>"
                 f"<td>{rb.get('format_lost', 0):.0%}</td><td>{rb['verdict_changed']:.0%}</td></tr>")
    if not rows:
        return ""
    return ("<h2>Does the wording matter?</h2><p class=note>The same questions asked in three different wordings. "
            "The picture and the right answer are identical, so a robust model gives the same answer each time. "
            "<b>Answer changed</b> counts only questions where every wording got an answer, comparing meaning "
            "(57 and 57.0 are the same); <b>lost the answer format</b> is how often one wording got no usable answer "
            "at all while another did.</p>"
            "<table><tr><th>Model</th><th>Questions</th><th>Accuracy per wording</th><th>Answer changed</th>"
            f"<th>Lost the answer format</th><th>Went from right to wrong (or back)</th></tr>{rows}</table>")


def _grounding_section(image_runs: dict) -> str:
    rows = ""
    for r in image_runs.values():
        g = r.get("grounding")
        if not g:
            continue
        looked = "–" if g["looked_right"] is None else f"{g['looked_right']:.0%}"
        rows += (f"<tr><td>{_esc(r['model'])}</td><td>{g['n']}</td><td>{g['located']}</td><td>{looked}</td>"
                 f"<td>{g['right_answer_wrong_place']}</td><td>{g['wrong_answer_right_place']}</td></tr>")
    if not rows:
        return ""
    return ("<h2>Did it look in the right place?</h2><p class=note>For questions about one gauge, table row or "
            "receipt line, the model was also asked where in the picture it found the answer. Pointing at the right "
            "place but answering wrongly means it <i>misread</i>; answering right while pointing elsewhere suggests "
            "a lucky guess.</p><table><tr><th>Model</th><th>Questions</th><th>Gave a location</th>"
            "<th>Pointed at the right place</th><th>Right answer, wrong place</th><th>Right place, wrong answer</th>"
            f"</tr>{rows}</table>")


SUMMARY_CSS = """
@page{size:A4;margin:12mm}*{box-sizing:border-box}body{font:12.5px/1.5 Inter,ui-sans-serif,system-ui,sans-serif;color:#24272d;margin:0;background:#eef0f3}
.page{width:210mm;min-height:297mm;margin:0 auto;padding:14mm;background:#fff}h1{font-size:24px;margin:0;letter-spacing:-.02em}
.kicker{color:#776aa8;font-size:9px;font-weight:700;letter-spacing:.16em}.sub{color:#68707b;margin:2px 0 10px}
h2{font-size:14px;margin:14px 0 6px}ul{margin:0;padding-left:18px}li{margin:3px 0}.model{font-weight:700}
.minis{display:grid;grid-template-columns:1fr 1fr;gap:8px}.mini{border:1px solid #e3e5ea;border-radius:10px;padding:6px 8px}
.mini h4{margin:0 0 2px;font-size:11px}.mini svg{width:100%;height:auto}svg .tick{font-size:10px;fill:#737c87}
.fails{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.fail{border:1px solid #e3e5ea;border-radius:10px;overflow:hidden;font-size:11px}
.fail img{width:100%;height:120px;object-fit:contain;background:#0d1526;display:block}.fail div{padding:6px 8px}
.ok{color:#238760;font-weight:650}.bad{color:#bf555b;font-weight:650}.foot{margin-top:12px;color:#8a919b;font-size:10px}
.print{position:fixed;right:18px;top:18px;padding:9px 14px;border:0;border-radius:10px;background:#7768b4;color:#fff;font:inherit;cursor:pointer}
@media print{body{background:#fff}.page{margin:0;padding:0;width:auto;min-height:0}.print{display:none}}
"""


def _summary_failures(image_runs: dict, tasks: dict, k: int = 3) -> list[tuple[str, dict, dict]]:
    """Up to k failure examples from different picture types, from the first real model."""
    picked, seen = [], set()
    for r in image_runs.values():
        if r["model"] in BASELINES:
            continue
        for f in r["failures"]:
            t = tasks[f["task_id"]]
            if t["family"] in seen or not t["answerable"] or f["parsed"] is None:
                continue
            seen.add(t["family"])
            picked.append((r["model"], t, f))
            if len(picked) == k:
                return picked
    return picked


def build_summary(run_dir: Path, manifest: dict, metrics: dict, tasks: dict, out: Path) -> Path:
    """A one-page, printable summary (key findings, the steepest breaking points, three failures)."""
    image_runs = {k: v for k, v in metrics["runs"].items() if not v["text_only"]}
    findings = _key_findings(image_runs)
    charts = {}
    for r in image_runs.values():
        for bp in r.get("breaking_points", []):
            c = charts.setdefault((bp["family"], bp["axis"]), {"levels": bp["levels"], "series": {}, "drop": -9})
            c["levels"] = _merge_levels(c["levels"], bp["levels"])
            c["series"][r["model"]] = dict(zip(bp["levels"], bp["points"]))
            if r["model"] not in BASELINES and bp["drop"] is not None:
                c["drop"] = max(c["drop"], bp["drop"])
    top = sorted(charts.items(), key=lambda kv: -kv[1]["drop"])[:2]
    minis = "".join(_line_chart(f"{_family_label(f)}: {AXIS_LABELS.get(a, a.replace('_', ' '))}", c["levels"],
                                {m: [p.get(lv) for lv in c["levels"]] for m, p in c["series"].items()},
                                colours=_model_colours(r["model"] for r in image_runs.values()))
                    for (f, a), c in top)
    fails = "".join(f'<div class=fail><img src="../{_esc(t["image"])}" alt="example"><div><b>{_esc(m)}</b> · '
                    f'{_esc(_family_label(t["family"]))}<br>{_esc(t["text"])}<br>Right: <span class=ok>'
                    f'{_ans(t["answer"])}</span> · Model: <span class=bad>{_esc(f["parsed"])}</span></div></div>'
                    for m, t, f in _summary_failures(image_runs, tasks))
    page = (f"<!doctype html><html><head><meta charset=utf-8><title>BlindSpot summary</title><style>{SUMMARY_CSS}"
            "</style></head><body><button class=print onclick='window.print()'>Save as PDF</button><div class=page>"
            "<span class=kicker>BLINDSPOT · WHERE VISION MODELS STOP SEEING</span><h1>Evaluation summary</h1>"
            f"<p class=sub>{metrics['n_tasks']} verified picture questions across {len(manifest['families'])} "
            f"picture types · generated with seed {manifest['config']['seed']} · answers checked against the "
            "scene data, not judged by an AI</p>"
            + ("<h2>Key findings</h2><ul>" + "".join(f"<li>{x}</li>" for x in findings) + "</ul>" if findings else
               "<p>No model results yet.</p>")
            + (f"<h2>Where it breaks</h2><div class=minis>{minis}</div>" if minis else "")
            + (f"<h2>Examples it got wrong</h2><div class=fails>{fails}</div>" if fails else "")
            + "<p class=foot>Ranges in brackets are 95% confidence intervals. Full report: index.html · all "
              "questions: tasks.html · raw data: details.json</p></div></body></html>")
    path = out / "summary.html"
    path.write_text(page, encoding="utf-8")
    return path


def export_pdf(html_path: Path) -> Path | None:
    """Print the summary page to PDF with a locally installed Chrome/Chromium, if there is one."""
    import shutil
    import subprocess

    browser = next((b for b in ("google-chrome", "chromium", "chromium-browser", "brave-browser", "microsoft-edge")
                    if shutil.which(b)), None)
    if not browser:
        return None
    pdf = html_path.with_suffix(".pdf")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html_path.resolve().as_uri()],
                   check=False, capture_output=True, timeout=120)
    return pdf if pdf.exists() else None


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
        ci = (f'<br>95% range: {o["lo"]:.0%}–{o["hi"]:.0%}' if o.get("lo") is not None else "")
        parts.append(f'<div class="card"><div class="sub">{_esc(r["model"])}</div>'
                     f'<div class="big">{score_label}</div>'
                     f'<div class="sub">Answered {o["correct"]} of {o["n"]} questions correctly{ci}'
                     f'{extra}</div></div>')
    parts.append("</div>")
    findings = _key_findings(image_runs)
    if findings:
        parts.insert(1, '<section class=findings><h2>Key findings</h2>'
                        '<p class=ci-note>Ranges in brackets are 95% confidence intervals: with few questions the true '
                        f'score could be anywhere in that range. Groups with fewer than {MIN_N} questions are left out here '
                        'and shown faded in the charts.</p><ul>'
                        + "".join(f"<li>{f}</li>" for f in findings) + "</ul></section>")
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
        parts.append(_bars("Questions answered correctly", family_labels, family_series,
                           note=f"Lines show the 95% range. Faded bars are based on fewer than {MIN_N} questions."))

        # hardest skills, with ranges, for each real model
        rows = ""
        for r in image_runs.values():
            if r["model"] in BASELINES:
                continue
            ranked = sorted(((k, a) for k, a in r["by_skill"].items() if a["n"]), key=lambda x: x[1]["acc"])
            for k, a in ranked[:8]:
                few = " class=few" if a["n"] < MIN_N else ""
                rows += (f"<tr{few}><td>{_esc(r['model'])}</td><td>{_esc(_skill_label(k))}</td>"
                         f"<td>{a['correct']} / {a['n']}</td><td>{_pct_ci(a)}</td></tr>")
        if rows:
            parts.append("<h2>Hardest skills</h2><p class=note>The skills each model got wrong most often. "
                         f"Greyed rows have fewer than {MIN_N} questions, so treat them as a hint, not a result.</p>"
                         "<table><tr><th>Model</th><th>Skill</th><th>Correct</th><th>Score (95% range)</th></tr>"
                         + rows + "</table>")

        parts.append(_breaking_section(image_runs))
        parts.append(_why_wrong_section(image_runs))
        parts.append(_style_section(image_runs))
        parts.append(_robustness_section(image_runs))
        parts.append(_grounding_section(image_runs))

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
        parts.append("<h2 id=missed>Questions the model missed</h2><p class=note>One card per picture: the picture once, then "
                     "every question the model got wrong about it, with the expected answer and the model’s answer."
                     "</p><div class=gallery>")
        for r in image_runs.values():
            by_picture: dict[str, list] = defaultdict(list)     # keeps the order of first appearance
            for f in r["failures"]:
                by_picture[tasks[f["task_id"]]["image"]].append((tasks[f["task_id"]], f))
            for image, missed in by_picture.items():
                t0 = missed[0][0]
                count = f"{len(missed)} missed question{'s' if len(missed) > 1 else ''}"
                items = "".join(
                    f'<li>{_esc(t["text"])}<span class=qa>Expected: <span class=ok>{_ans(t["answer"])}</span> · '
                    f'Model: <span class=bad>{_esc(f["parsed"]) if f["parsed"] is not None else "no answer"}'
                    f'</span></span></li>' for t, f in missed)
                parts.append(f'<div class="tile missed"><img loading=lazy src="../{_esc(image)}" alt="Example picture">'
                             f'<div><b>{_esc(r["model"])}</b> · {_esc(_family_label(t0["family"]))} · '
                             f'<span class=note>{count}</span><ol>{items}</ol></div></div>')
        parts.append("</div>")

    parts.append('<div class="report-actions"><a class="report-button primary" href="tasks.html">Browse all questions and answers <span aria-hidden="true">→</span></a>'
                 '<a class="report-button" href="summary.html">One-page summary (PDF) <span aria-hidden="true">↗</span></a>'
                 '<a class="report-button" href="details.json">Download detailed data <span aria-hidden="true">↓</span></a></div></main></div>')
    page = f"<!doctype html><html><head><meta charset=utf-8><title>BlindSpot report</title><style>{GLASS_CSS}</style></head><body>{''.join(parts)}</body></html>"
    (out / "index.html").write_text(page, encoding="utf-8")
    _build_task_browser(run_dir, tasks, metrics, out)
    build_summary(run_dir, manifest, metrics, tasks, out)
    return out / "index.html"


PROBE_LABELS = {"__text-only": "without the picture", "__style1": "reworded question 1",
                "__style2": "reworded question 2", "__grounding": "asked where it looked"}


def _result_label(stem: str, records: list[dict]) -> str:
    """'qwen2.5vl_7b__text-only' -> 'qwen2.5vl:7b (without the picture)'."""
    name = records[0].get("model", stem) if records else stem
    probes = [label for suffix, label in PROBE_LABELS.items() if suffix in stem]
    return f"{name} ({', '.join(probes)})" if probes else name


def _build_task_browser(run_dir: Path, tasks: dict, metrics: dict, out: Path):
    answers = defaultdict(lambda: defaultdict(list))
    # Preserve every result line, including retries for the same task.
    for path in sorted((run_dir / "results").glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    answers[rec["task_id"]][path.stem].append(rec)

    # One card per picture: the picture once, then every question asked about it.
    by_picture: dict[str, list[dict]] = defaultdict(list)     # keeps the order of first appearance
    for task in tasks.values():
        by_picture[task["image"]].append(task)

    tiles = []
    for image, picture_tasks in by_picture.items():
        questions = []
        for task in picture_tasks:
            result_data = answers.get(task["task_id"], {})
            model_lines = "".join(
                f"<li><b>{_esc(_result_label(key, records))}</b>: " + "; ".join(
                    f"<span class={'ok' if result.get('correct') else 'bad'}>"
                    f"{_esc(result.get('parsed') if result.get('parsed') is not None else result.get('error') or 'no answer')}</span>"
                    for result in records
                ) + "</li>"
                for key, records in result_data.items()
            )
            details = _esc(json.dumps({"task": task, "results": result_data}, indent=2,
                                      ensure_ascii=False, default=str))
            questions.append(
                f'<li class=q data-qtype="{_esc(task["qtype"])}"><b>{_esc(task["text"])}</b>'
                f'<span class=qa>Expected: <span class=ok>{_ans(task["answer"])}</span>'
                f'{" ± " + _esc(task["tolerance"]) if task["answer_type"] == "number" and task["answerable"] else ""}'
                f'</span>{"<ul>" + model_lines + "</ul>" if model_lines else ""}'
                f'<details><summary>Technical details</summary><pre>{details}</pre></details></li>'
            )
        t0 = picture_tasks[0]
        n = len(picture_tasks)
        tiles.append(
            f'<div class="tile picture" data-family="{_esc(t0["family"])}">'
            f'<img loading=lazy src="../{_esc(image)}" alt="task image"><div>'
            f'<b>{_esc(_family_label(t0["family"]))}</b> · <span class=note>{_esc(t0["scene_id"])}'
            f'{" · style " + str(t0["variant"] + 1) if t0.get("variant") else ""} · {n} question{"s" if n > 1 else ""}'
            f'</span><ol>{"".join(questions)}</ol></div></div>'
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
function apply(){const fv=f.value,qv=q.value.toLowerCase();document.querySelectorAll('.tile.picture').forEach(card=>{
let shown=0;card.querySelectorAll('li.q').forEach(li=>{const ok=!qv||li.textContent.toLowerCase().includes(qv);
li.style.display=ok?'':'none';shown+=ok});card.style.display=(!fv||card.dataset.family===fv)&&shown?'':'none'})}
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

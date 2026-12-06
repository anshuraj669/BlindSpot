"""Command-line interface.

  blindspot families                             list image families and their difficulty knobs
  blindspot generate --family gauges --family charts -n 100 --seed 42 --out runs/demo
  blindspot eval runs/demo --model claude --model openai --model random [--text-only] [--limit 50]
  blindspot report runs/demo                     build runs/demo/report/index.html
  blindspot demo --out runs/demo                 offline end-to-end demo (no API key needed)
  blindspot compare runs/free --free -n 30       free models only: every Ollama vision model + Gemini
  blindspot export runs/x --model M --out runs/x-train   new training data from M's failures
  blindspot leaderboard runs                     rank every model across every run
  blindspot mutate -n 30                         mutation test: do the verifiers catch a broken renderer?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from blindspot.core.family import list_families
from blindspot.core.generate import GenerateConfig, generate


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from ./.env into the environment (no extra dependency).
    Variables already set in the shell win; empty values are ignored."""
    import os

    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip().removeprefix("export ").strip(), val.strip().strip("'\"")
        if key and val and key not in os.environ:
            os.environ[key] = val


def _kv(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"--set expects axis=value, got {it!r}")
        out[k] = v
    return out


def cmd_families(args):
    for f in list_families():
        print(f"{f.name}  (v{f.version})  {f.title}")
        print(f"  use case: {f.application}")
        for axis, levels in f.all_axes().items():
            print(f"  {axis:14s} {levels}")
        print()


def cmd_generate(args):
    cfg = GenerateConfig(families=args.family or [f.name for f in list_families()], n_scenes=args.n, seed=args.seed,
                         variants=args.variants, overrides=_kv(args.set), sweep=args.sweep)
    print(f"generating {cfg.n_scenes} scenes -> {args.out}")
    m = generate(cfg, args.out)
    print(json.dumps(m["counts"]))
    from blindspot.report.build import build_report
    print(f"report: {build_report(args.out)}")
    bad = [b for b in m["dataset_checks"]["answer_balance"] if not b["ok"]]
    for b in bad:
        print(f"  warning: {b['family']}/{b['qtype']} answers imbalanced ({b['most_common']} = {b['share']:.0%})")


def cmd_eval(args):
    from blindspot.eval.runner import run_eval
    from blindspot.models import FatalModelError, make_model

    for spec in args.model:
        opts = {}
        if spec.startswith("claude"):
            opts = {"effort": args.effort, "fallbacks": not args.no_fallback}
        elif spec.startswith("openai"):
            opts = {"effort": args.effort}
        try:
            model = make_model(spec, **opts)
        except FatalModelError as e:
            raise SystemExit(f"{spec}: {e}") from None
        run_eval(args.run, model, text_only=args.text_only, limit=args.limit,
                 families=args.family, workers=args.workers)
        for style in ((1, 2) if args.robustness else ()):
            run_eval(args.run, model, limit=args.limit, families=args.family, workers=args.workers, style=style)
        if args.grounding:
            run_eval(args.run, model, limit=args.limit, families=args.family, workers=args.workers, grounding=True)
    if not args.no_report:
        cmd_report(args)


def cmd_report(args):
    from blindspot.report.build import build_report, export_pdf

    path = build_report(args.run)
    print(f"report: {path}")
    print(f"one-page summary: {path.parent / 'summary.html'}")
    if getattr(args, "pdf", False):
        pdf = export_pdf(path.parent / "summary.html")
        print(f"pdf: {pdf}" if pdf else "pdf: no Chrome/Chromium found; open summary.html and use Save as PDF")


def cmd_demo(args):
    """Generate a small set and score the offline baselines; no API key needed."""
    from blindspot.eval.runner import run_eval
    from blindspot.models import make_model
    from blindspot.report.build import build_report

    generate(GenerateConfig(families=[f.name for f in list_families()], n_scenes=args.n, seed=args.seed, variants=2), args.out)
    for spec in ("oracle", "random"):
        run_eval(args.out, make_model(spec))
    run_eval(args.out, make_model("random"), text_only=True)
    print(f"report: {build_report(args.out)}")


def cmd_compare(args):
    """Free model comparison: every installed Ollama vision model and Gemini (if a key is set), plus the
    random baseline and the text-only probe, on the same tasks, in one report. Never uses paid providers."""
    import os

    from blindspot.eval.runner import run_eval
    from blindspot.models import FatalModelError, make_model
    from blindspot.models.ollama import vision_models
    from blindspot.report.build import build_report

    run = Path(args.run)
    if not (run / "tasks.jsonl").exists():
        print(f"no task set in {run}: generating {args.n} scenes (seed {args.seed})")
        generate(GenerateConfig(families=[f.name for f in list_families()], n_scenes=args.n, seed=args.seed,
                                variants=args.variants), run)

    specs: list[tuple[str, int | None]] = []
    try:
        specs += [(f"ollama:{m}", args.limit) for m in vision_models()]
    except OSError as e:
        print(f"skipping Ollama: not reachable ({e})")
    if not args.no_gemini and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        for m in args.gemini_model or [None]:
            specs.append((f"gemini:{m}" if m else "gemini", args.gemini_limit))
    if not specs:
        raise SystemExit("no free model available: start Ollama with a vision model (e.g. `ollama pull qwen2.5vl:7b`) "
                         "or set GEMINI_API_KEY in .env")
    print("models: " + ", ".join(s for s, _ in specs))

    run_eval(run, make_model("random"), limit=args.limit)
    for spec, limit in specs:
        # Probes (text-only, reworded prompts, grounding) run on local models only, to save free cloud quota.
        local = spec.startswith("ollama")
        passes = [{}]
        if local:
            passes += [{"text_only": True}] if args.text_only else []
            passes += [{"style": 1}, {"style": 2}] if args.robustness else []
            passes += [{"grounding": True}] if args.grounding else []
        for extra in passes:
            try:
                run_eval(run, make_model(spec), limit=limit, workers=1, **extra)
            except (FatalModelError, SystemExit) as e:   # e.g. a used-up daily quota: keep the others going
                print(f"  {spec}: stopped: {e}")
                break
    print(f"report: {build_report(run)}")


def cmd_export(args):
    from blindspot.export import export_failures

    export_failures(args.run, args.model, args.out, n=args.n, seed=args.seed)


def cmd_leaderboard(args):
    from blindspot.report.leaderboard import build_leaderboard

    print(f"leaderboard: {build_leaderboard(args.root, args.out)}")


def cmd_mutate(args):
    from blindspot import mutation

    res = mutation.run(args.n, args.seed, args.family or None)
    print(mutation.format_table(res))
    for r in res["rows"]:
        if r["survivors"]:
            print(f"survived: {r['family']} / {r['mutant']}: {', '.join(r['survivors'][:8])}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))


def cmd_ui(args):
    from blindspot.web import serve
    serve(args.host, args.port)


def main(argv=None):
    _load_dotenv()
    p = argparse.ArgumentParser(prog="blindspot", description="BlindSpot")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("families", help="list image families").set_defaults(fn=cmd_families)

    g = sub.add_parser("generate", help="generate a validated task set")
    g.add_argument("--family", action="append", help="image family (repeatable); default: all built-ins")
    g.add_argument("-n", type=int, default=50, help="number of scenes")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--variants", type=int, default=1, help="style variants rendered per scene")
    g.add_argument("--set", action="append", metavar="AXIS=VALUE", help="fix a difficulty axis")
    g.add_argument("--sweep", metavar="AXIS", help="vary one axis evenly, others at easiest level")
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_generate)

    e = sub.add_parser("eval", help="run models on a task set")
    e.add_argument("run")
    e.add_argument("--model", action="append", required=True,
                   help="ollama[:model-id] | gemini[:model-id] | claude[:model-id] | openai[:model-id] | "
                        "random | oracle (repeatable)")
    e.add_argument("--text-only", action="store_true", help="ask without the image (guessability probe)")
    e.add_argument("--limit", type=int)
    e.add_argument("--family", action="append")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    e.add_argument("--no-fallback", action="store_true", help="disable server-side refusal fallback")
    e.add_argument("--no-report", action="store_true")
    e.add_argument("--robustness", action="store_true",
                   help="also ask every question in two other wordings; the report shows how often answers change")
    e.add_argument("--grounding", action="store_true",
                   help="also ask where in the image the model looked (gauges, tables, receipts)")
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("report", help="build the HTML report")
    r.add_argument("run")
    r.add_argument("--pdf", action="store_true", help="also print the one-page summary to summary.pdf (needs Chrome)")
    r.set_defaults(fn=cmd_report)

    d = sub.add_parser("demo", help="offline end-to-end demo with baselines")
    d.add_argument("--out", default="runs/demo")
    d.add_argument("-n", type=int, default=40)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=cmd_demo)

    c = sub.add_parser("compare", help="compare free models (Ollama vision models + Gemini) on one task set")
    c.add_argument("run", help="run folder; a task set is generated there if it has none")
    c.add_argument("--free", action="store_true", default=True,
                   help="free models only (the default and only mode: Claude/OpenAI are never used)")
    c.add_argument("-n", type=int, default=30, help="scenes to generate if the run folder is new")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--limit", type=int, help="tasks per local model (spread across families)")
    c.add_argument("--gemini-limit", type=int, default=20,
                   help="tasks per Gemini model (free tier allows ~20 requests/day per model)")
    c.add_argument("--gemini-model", action="append", help="Gemini model id (repeatable); default: the provider default")
    c.add_argument("--no-gemini", action="store_true")
    c.add_argument("--variants", type=int, default=2,
                   help="picture styles per scene if the run folder is new (2 = style-consistency check)")
    c.add_argument("--no-text-only", dest="text_only", action="store_false",
                   help="skip the text-only probe for local models")
    c.add_argument("--no-robustness", dest="robustness", action="store_false",
                   help="skip asking local models each question in two other wordings")
    c.add_argument("--no-grounding", dest="grounding", action="store_false",
                   help="skip asking local models where they looked")
    c.set_defaults(fn=cmd_compare)

    x = sub.add_parser("export", help="generate new training data from the kinds of task a model failed")
    x.add_argument("run", help="run folder with the model's results")
    x.add_argument("--model", required=True, help="model name as shown in the report, e.g. ollama:qwen2.5vl:7b")
    x.add_argument("--out", required=True, help="new folder for the training set")
    x.add_argument("-n", type=int, default=200, help="about how many training examples to make")
    x.add_argument("--seed", type=int, help="default: derived from the run's seed, so it never overlaps the test")
    x.set_defaults(fn=cmd_export)

    lb = sub.add_parser("leaderboard", help="rank every model across every run folder")
    lb.add_argument("root", nargs="?", default="runs", help="folder holding run folders (default: runs)")
    lb.add_argument("--out", help="output HTML file (default: <root>/leaderboard.html)")
    lb.set_defaults(fn=cmd_leaderboard)

    mu = sub.add_parser("mutate", help="mutation test: deliberately broken renderers must fail verification")
    mu.add_argument("-n", type=int, default=20, help="scenes per family")
    mu.add_argument("--seed", type=int, default=0)
    mu.add_argument("--family", action="append")
    mu.add_argument("--json", help="also write the results to this JSON file")
    mu.set_defaults(fn=cmd_mutate)

    u = sub.add_parser("ui", help="start the local browser UI")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=8000)
    u.set_defaults(fn=cmd_ui)

    args = p.parse_args(argv)
    if getattr(args, "out", None) and Path(args.out).exists() and args.cmd in ("generate", "demo") \
            and (Path(args.out) / "tasks.jsonl").exists():
        sys.exit(f"{args.out} already contains a task set; choose a new --out")
    args.fn(args)


if __name__ == "__main__":
    main()

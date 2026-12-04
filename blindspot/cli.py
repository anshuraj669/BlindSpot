"""Command-line interface.

  blindspot families                             list image families and their difficulty knobs
  blindspot generate --family gauges --family charts -n 100 --seed 42 --out runs/demo
  blindspot eval runs/demo --model claude --model openai --model random [--text-only] [--limit 50]
  blindspot report runs/demo                     build runs/demo/report/index.html
  blindspot demo --out runs/demo                 offline end-to-end demo (no API key needed)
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
    from blindspot.models import make_model

    for spec in args.model:
        opts = {}
        if spec.startswith("claude"):
            opts = {"effort": args.effort, "fallbacks": not args.no_fallback}
        elif spec.startswith("openai"):
            opts = {"effort": args.effort}
        model = make_model(spec, **opts)
        run_eval(args.run, model, text_only=args.text_only, limit=args.limit,
                 families=args.family, workers=args.workers)
    if not args.no_report:
        cmd_report(args)


def cmd_report(args):
    from blindspot.report.build import build_report

    path = build_report(args.run)
    print(f"report: {path}")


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
                   help="claude[:model-id] | openai[:model-id] | random | oracle (repeatable)")
    e.add_argument("--text-only", action="store_true", help="ask without the image (guessability probe)")
    e.add_argument("--limit", type=int)
    e.add_argument("--family", action="append")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    e.add_argument("--no-fallback", action="store_true", help="disable server-side refusal fallback")
    e.add_argument("--no-report", action="store_true")
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("report", help="build the HTML report")
    r.add_argument("run")
    r.set_defaults(fn=cmd_report)

    d = sub.add_parser("demo", help="offline end-to-end demo with baselines")
    d.add_argument("--out", default="runs/demo")
    d.add_argument("-n", type=int, default=40)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=cmd_demo)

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

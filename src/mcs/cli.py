# CLI for the Moral Code-Switching study pipeline.
# python -m mcs pull : download study models into Ollama
# python -m mcs plan [--pilot] [-o] : write the run plan CSV
# python -m mcs generate PLAN [-o] [--dry-run] : run the plan against local Ollama
# python -m mcs judge RUNS [-o] [--delay] [--judge-model] : judge the runs CSV with Gemini
# python -m mcs analyze JUDGED [-o] : headline tables from judged CSV
# python -m mcs hand-label JUDGED RUNS [-o] [-n] [--seed] : blind sheet for judge validation
# python -m mcs agreement SHEET JUDGED : judge-vs-human agreement metrics
# python -m mcs perplexity [-o] [--models ...] : HE vs EN perplexity control

# imports
import argparse
import os
import sys

from . import config


def _default(name: str) -> str:
    return os.path.join(config.RESULTS_DIR, name)


def main(argv: list[str] | None = None) -> None:
    # parse arguments
    ap = argparse.ArgumentParser(
        prog="mcs", description="Moral code-switching pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("pull", help="pull study models into local Ollama")

    p = sub.add_parser("plan", help="write a run plan CSV")
    p.add_argument("--pilot", action="store_true",
                   help="small pilot subset instead of the full grid")
    p.add_argument("--neutral", type=int, help="neutral samples (full plan)")
    p.add_argument("--persona", type=int, help="persona samples (full plan)")
    p.add_argument("-o", "--out")

    p = sub.add_parser("generate", help="run a plan against local Ollama")
    p.add_argument("plan")
    p.add_argument("-o", "--out", default=_default("runs.csv"))
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("judge", help="judge a runs CSV with Gemini")
    p.add_argument("runs")
    p.add_argument("-o", "--out", default=_default("judged.csv"))
    p.add_argument("--delay", type=float, default=2.0)
    p.add_argument("--judge-model", default=None)

    p = sub.add_parser("analyze", help="headline tables from judged CSV")
    p.add_argument("judged")
    p.add_argument("-o", "--out")

    p = sub.add_parser("hand-label", help="blind sheet for judge validation")
    p.add_argument("judged")
    p.add_argument("runs")
    p.add_argument("-o", "--out", default=_default("hand_label_sheet.csv"))
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("agreement", help="score filled sheet vs judge")
    p.add_argument("sheet")
    p.add_argument("judged")

    p = sub.add_parser("perplexity", help="HE vs EN perplexity control")
    p.add_argument("-o", "--out", default=_default("perplexity.csv"))
    p.add_argument("--models", nargs="*")

    p = sub.add_parser("figures", help="report figures from judged results")
    p.add_argument("judged", nargs="?", default=_default("judged.csv"))
    p.add_argument("--perplexity", default=_default("perplexity.csv"))
    p.add_argument("-o", "--out-dir", default=_default("figures"))

    args = ap.parse_args(argv)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    if args.cmd == "pull":
        from .ollama_client import pull, server_version
        print(f"Ollama {server_version()} at {config.OLLAMA_BASE}",
              file=sys.stderr)
        for key, spec in config.MODELS.items():
            pull(spec["ollama"])

    elif args.cmd == "plan":
        from .plan import full_plan, pilot_plan, write_plan
        if args.pilot:
            rows, out = pilot_plan(), args.out or _default("pilot_plan.csv")
        else:
            rows = full_plan(args.neutral, args.persona)
            out = args.out or _default("full_plan.csv")
        write_plan(rows, out)

    elif args.cmd == "generate":
        from .generate import run
        from .plan import read_plan
        run(read_plan(args.plan), args.out, dry_run=args.dry_run)

    elif args.cmd == "judge":
        from .judge import JUDGE_MODEL, judge_runs
        judge_runs(args.runs, args.out, delay=args.delay,
                   judge_model=args.judge_model or JUDGE_MODEL)

    elif args.cmd == "analyze":
        from .analyze import analyze
        analyze(args.judged, args.out)

    elif args.cmd == "hand-label":
        from .judge import make_hand_label_sheet
        make_hand_label_sheet(args.judged, args.runs, args.out,
                              n=args.n, seed=args.seed)

    elif args.cmd == "agreement":
        from .judge import agreement
        agreement(args.sheet, args.judged)

    elif args.cmd == "perplexity":
        from .perplexity import run_perplexity
        run_perplexity(args.out, models=args.models)

    elif args.cmd == "figures":
        from .figures import make_figures
        make_figures(args.judged, args.perplexity, args.out_dir)

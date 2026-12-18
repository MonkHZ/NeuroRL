"""Command line entry point. Run from the repository root."""

import argparse
from http.client import HTTPException
import json
from pathlib import Path
import re

from . import RESULTS
from .analysis import score_actions, score_labels
from .experiments import prepare
from .pilot import write_pilot
from .runner import collect, load_plan


def slug(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("Use a short alphanumeric name, hyphens or underscores")
    return value


def store_report(name, data):
    RESULTS.mkdir(exist_ok=True, parents=True)
    path = RESULTS / name
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(prog="python -m neurorl", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pilot", help="replay the 12 historical ratings offline")
    commands.add_parser("prepare", help="rebuild synthetic cards and requests offline")
    small = commands.add_parser("screen", help="run the 30-card feasibility study with llama.cpp")
    small.add_argument("--runtime", type=Path, required=True, help="path to llama-server")
    small.add_argument("--models", type=Path, required=True, help="directory with verified GGUF files")
    small.add_argument("--device", default="Vulkan0")
    small.add_argument("--slots", type=int, choices=range(1, 9), default=4)
    commands.add_parser("score-screen", help="summarize the local 30-card exploratory run")
    commands.add_parser("compare", help="summarize both benchmark runs")
    forage = commands.add_parser("forage", help="compare survival and behavior in a foraging task")
    forage.add_argument("--report-only", action="store_true", help="verify saved policies and rebuild reports")
    forage.add_argument("--runtime", type=Path, help="optional llama-server path to regenerate features")
    forage.add_argument("--models", type=Path, help="GGUF directory for use with --runtime")
    forage.add_argument("--device", default="Vulkan0")
    strategies = commands.add_parser("strategies", help="compare successful strategies and stress memory")
    strategies.add_argument("--replay", action="store_true", help="rescore saved policies without training")
    timing = commands.add_parser("timing", help="separate the effects of training and acting with stress")
    timing.add_argument("--replay", action="store_true", help="use the recorded calibration and fitted policies")
    recovery = commands.add_parser("recovery", help="trace missed meals and test recovery and emotions")
    recovery.add_argument("--replay", action="store_true", help="use frozen policies and regenerate the scores")
    bench = commands.add_parser("benchmark", help="compare reward functions on slippery FrozenLake")
    bench.add_argument("--stage", choices=("tabular", "heads", "all"), default="all")
    bench.add_argument("--followup", action="store_true", help="use the fresh seeds and pain controls")
    bench.add_argument("--runtime", type=Path, help="optional llama-server path to recompute features")
    bench.add_argument("--models", type=Path, help="directory of GGUF files, used with --runtime")
    bench.add_argument("--device", default="Vulkan0")
    run = commands.add_parser("run", help="collect or resume requests using local Ollama")
    run.add_argument("experiment", choices=["labels", "actions"])
    run.add_argument("--family", type=slug, required=True)
    run.add_argument("--model", required=True, help="installed local model tag")
    run.add_argument("--limit", type=int, help="maximum number of new requests")
    labels = commands.add_parser("score", help="score three complete label runs")
    labels.add_argument("files", type=Path, nargs=3, metavar="FILE")
    actions = commands.add_parser("score-actions", help="score one complete action run")
    actions.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "pilot":
            from .report import render
            rows, checks = write_pilot()
            render(rows, checks, RESULTS / "pilot.html")
            print(f"Report at {RESULTS / 'pilot.html'}")
        elif args.command == "prepare":
            prepare()
        elif args.command == "screen":
            from .screen import run_screen
            run_screen(args.runtime, args.models, args.device, args.slots)
        elif args.command == "score-screen":
            from .screen import score_screen
            store_report("screen.json", score_screen(RESULTS / "runs" / "screen"))
        elif args.command == "compare":
            from .comparison import comparison
            comparison(RESULTS / "lake")
            print(f"Report at {RESULTS / 'lake' / 'comparison.md'}")
        elif args.command == "forage":
            try:
                from .forage.report import report
                from .forage.study import OUTPUT, run
                from .forage import strength
            except ModuleNotFoundError as exc:
                if exc.name != "numpy":
                    raise
                parser.error("Install NumPy with python -m pip install -r requirements-rl.txt")
            if bool(args.models) != bool(args.runtime) or (args.report_only and args.runtime):
                parser.error("Supply --models and --runtime together for a fresh training run only")
            if not args.report_only:
                if args.runtime:
                    from .forage.encode import extract
                    extract(args.runtime, args.models, args.device, OUTPUT / "features")
                    fixed = run(features=OUTPUT / "features")
                else:
                    fixed = run()
                strength.run(fixed)
            report()
            print(f"Report at {OUTPUT / 'comparison.md'}")
        elif args.command == "recovery":
            try:
                from .forage import figure, meals, recovery, window
            except ModuleNotFoundError as exc:
                if exc.name != "numpy":
                    raise
                parser.error("Install NumPy with python -m pip install -r requirements-rl.txt")
            meals.intervals(meals.run())
            if not args.replay:
                recovery.train()
                window.train()
            policies = recovery.load()
            recovery.evaluate_all(policies)
            recovery.diversity(policies)
            _, contrasts = recovery.summarize()
            figure.emotion_effects(contrasts, recovery.OUTPUT)
            print(f"Survival and diversity criteria met? {recovery.passes(contrasts)}")
            window.evaluate()
            print(f"Saved results in {recovery.OUTPUT}")
        elif args.command == "timing":
            try:
                from .forage import timing
            except ModuleNotFoundError as exc:
                if exc.name != "numpy":
                    raise
                parser.error("Install NumPy with python -m pip install -r requirements-rl.txt")
            if not args.replay:
                timing.train()
            _, comparisons = timing.summarize(timing.evaluate())
            timing.strategies()
            for r in comparisons:
                if r["metric"] == "survival" and r["world"] == "standard":
                    print(f"{r['policy']} vs {r['baseline']}  {100*r['difference']:+.2f} pp")
            print(f"Saved results in {timing.OUTPUT}")
        elif args.command == "strategies":
            try:
                from .forage import strategies, stress
            except ModuleNotFoundError as exc:
                if exc.name != "numpy":
                    raise
                parser.error("Install NumPy with python -m pip install -r requirements-rl.txt")
            if not args.replay:
                strategies.train()
                stress.train()
            strategies.score()
            _, matched = strategies.summarize()
            stress.summarize(stress.evaluate())
            stress.followup_contrasts(stress.followup())
            for r in matched:
                if r["metric"] in ("survival", "diversity", "stable") and r["width_pp"] == .5:
                    print(f"Adaptive vs {r['control']}  {r['metric']}  {100*r['difference']:+.2f} pp")
            print(f"Saved results in {strategies.FOLDER}")
        elif args.command == "benchmark":
            from .features import cached_kernels, extract
            from .lake import run_benchmark
            try:
                import gymnasium
            except ImportError:
                parser.error("Install benchmark packages with python -m pip install -r requirements-rl.txt")
            if bool(args.models) != bool(args.runtime):
                parser.error("--runtime and --models must be given together")
            print(f"Gymnasium {gymnasium.__version__}")
            if args.stage in ("tabular", "all"):
                run_benchmark(RESULTS / "lake", followup=args.followup)
            if args.stage in ("heads", "all"):
                features = (extract(args.runtime, args.models, args.device)
                            if args.runtime else cached_kernels())
                run_benchmark(RESULTS / "lake", features, followup=args.followup)
        elif args.command == "run":
            path = RESULTS / "runs" / f"{args.experiment}-{args.family}.jsonl"
            collect(load_plan(args.experiment), path, args.family, args.model, args.limit)
        elif args.command == "score":
            report, cards = score_labels(args.files, load_plan("labels"))
            print(f"Gate {report['gate']}. {report['qualifying_dimensions']} of 9 dimensions qualify.")
            store_report("agreement.json", report)
            store_report("consensus.json", cards)
        elif args.command == "score-actions":
            report = score_actions(args.file, load_plan("actions"))
            store_report(f"choices-{args.file.stem}.json", report)
    except (OSError, HTTPException, ValueError, KeyError, ArithmeticError) as error:
        parser.exit(1, f"Stopped. {error}\n")


if __name__ == "__main__":
    main()

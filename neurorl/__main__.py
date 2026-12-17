"""Command line entry point. Run from the folder containing the blueprint."""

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
    except (OSError, HTTPException, ValueError, KeyError) as error:
        parser.exit(1, f"Stopped. {error}\n")


if __name__ == "__main__":
    main()

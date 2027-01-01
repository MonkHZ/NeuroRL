"""Fresh rollouts of a restriction identified after the primary trust analysis."""

import csv

import numpy as np

from .trust import (CONTEXTS, FOLDER, GATES, PRIMARY, TRIALS, TRUST_SEEDS, evaluate,
                    read_gates, save, summarize)

OFFSET = 2_000_000
ARMS = ("learned_veto", "confidence_veto", "always_veto", "full", "split", "joint", "neither")


def restrictions(row):
    original = dict(zip(GATES, read_gates(row), strict=True))
    cancel = np.arange(2*CONTEXTS) >= CONTEXTS
    return dict(learned_veto=original["full"] & cancel,
                confidence_veto=original["confidence"] & cancel,
                always_veto=cancel, full=original["full"])


def replay(folder=FOLDER):
    with (folder/"policies.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [int(row["seed"]) for row in rows] != list(TRUST_SEEDS):
        raise ValueError("Unexpected trust seeds")
    scores = {}
    for count, row in enumerate(rows, 1):
        for world in PRIMARY:
            results, _ = evaluate(row, world, TRIALS[world], gate_map=restrictions(row), offset=OFFSET)
            for name in ARMS:
                metrics = results[name]
                if name.endswith("_veto") and metrics["starts"]:
                    raise AssertionError("Veto initiated an escape")
                scores[int(row["seed"]), world, name] = metrics
        if count % 24 == 0:
            print(f"Scored veto rules for {count}/{len(rows)} seeds", flush=True)
    pairs = [("learned_veto", other) for other in ARMS[1:]]
    pairs.extend([("confidence_veto", "split"), ("always_veto", "split")])
    save(folder/"veto_scores.csv", [dict(seed=s, world=w, arm=a, **v)
                                    for (s, w, a), v in scores.items()])
    summarize(folder, scores, prefix="veto_", worlds=PRIMARY, arms=ARMS, pairs=pairs)


if __name__ == "__main__":
    replay()

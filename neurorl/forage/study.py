"""Train, select fixed controls, then evaluate fresh policies in all worlds."""

import csv
from statistics import fmean

from .. import DATA, RESULTS
from .encode import FAMILIES, load_kernel
from .evaluation import evaluate
from .train import ONLINE, batch, fitted, online, projection
from .world import ARMS, GRID, WORLDS

VALIDATION = range(4100, 4108)
TEST = range(5100, 5124)
LEARNERS = (*ONLINE, "Fitted table", *FAMILIES)
VARIANTS = ("survival", "injury", "balanced", "tuned", "body", "stress", "adaptive")
OUTPUT = RESULTS / "forage"


def choose_fixed(scores):
    """Prefer viable switches among fixed candidates within 3 points of peak survival."""
    if set(scores) != {r.name for r in GRID}:
        raise ValueError("Expected the complete grid")
    best = max(v[0] for v in scores.values())
    candidates = [r for r in GRID if scores[r.name][0] >= best-.03]
    return max(candidates, key=lambda r: (scores[r.name][1], scores[r.name][0]))


def save(path, records):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: round(x, 10) if isinstance(x, float) else x for k, x in row.items()})


def policies(learner, seeds, rewards, features):
    projector = projection(load_kernel(learner, features)) if learner in FAMILIES else None
    for seed in seeds:
        if learner in ONLINE:
            decisions = [online(learner, seed, arm) for arm in rewards]
        else:
            decisions = fitted(batch(seed, rewards), projector)
        yield from ((seed, r, p) for r, p in zip(rewards, decisions, strict=True))


def train_study(folder, prefix, learners, features, validation_seeds, test_seeds,
                grid, choose, test_arms, worlds):
    folder.mkdir(parents=True, exist_ok=True)
    validation, results, frozen, winners = [], [], [], {}
    for learner in learners:
        print(f"{learner} — evaluating validation grid", flush=True)
        records = []
        for seed, arm, policy in policies(learner, validation_seeds, grid, features):
            metrics = evaluate(policy, "standard")
            records.append(dict(learner=learner, seed=seed, arm=arm.name,
                                survival=metrics["survival"], viable2=metrics["viable2"]))
        scores = {arm.name: tuple(fmean(r[k] for r in records if r["arm"] == arm.name)
                                  for k in ("survival", "viable2")) for arm in grid}
        winner = winners[learner] = choose(scores)
        for r in records:
            validation.append(dict(**r, selected=int(r["arm"] == winner.name)))
        print(f"{learner} — {winner.name} selected. Training fresh seeds.", flush=True)
        for seed, arm, policy in policies(learner, test_seeds, test_arms(learner, winner), features):
            variant = "tuned" if arm in GRID else arm.name
            key = dict(learner=learner, seed=seed, arm=variant)
            frozen.append(dict(**key, decisions="".join(str(a) for a in policy)))
            for world in worlds:
                results.append(dict(**key, world=world, **evaluate(policy, world)))
    save(folder / f"{prefix}validation.csv", validation)
    save(folder / f"{prefix}policies.csv", frozen)
    save(folder / f"{prefix}scores.csv", results)
    print(f"{len(frozen)} policies evaluated across {len(worlds)} condition(s).", flush=True)
    return winners


def run(folder=OUTPUT, features=DATA / "forage"):
    return train_study(folder, "", LEARNERS, features, VALIDATION, TEST, GRID,
                       choose_fixed, lambda learner, winner: (*ARMS, winner), WORLDS)

"""Verify complete paired experiments and replay all policies before making claims."""

import csv
from itertools import product
from math import isfinite, sqrt
from statistics import fmean, stdev

import numpy as np

from .evaluation import evaluate, survivor_actions
from .study import save

# Two-sided 95% t critical values keyed by the number of paired training seeds.
CRITICAL = {24: 2.06865761041904, 48: 2.01174051372977}
COUNTS = ("turns", "food", "hits", "effective", "survivor_effective")


def paired(x, y):
    if len(x) != len(y) or len(x) not in CRITICAL:
        raise ValueError("Unexpected paired sample size")
    delta = [a-b for a, b in zip(x, y, strict=True)]
    mean = fmean(delta)
    radius = CRITICAL[len(x)] * stdev(delta) / sqrt(len(x))
    return mean, mean-radius, mean+radius


def read_grid(path, keys, dimensions):
    expected = set(product(*dimensions))
    records = {}
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            row["seed"] = int(row["seed"])
            index = tuple(row.pop(key) for key in keys)
            if index not in expected:
                raise ValueError(f"{path.name} duplicate or unexpected key {index}")
            expected.remove(index)
            records[index] = row
    if expected:
        raise ValueError(f"{path.name} missing {len(expected)} rows")
    return records


def selection(path, learners, seeds, grid, choose):
    names = [r.name for r in grid]
    data = read_grid(path, ("learner", "arm", "seed"), (learners, names, seeds))
    winners = {}
    for learner in learners:
        scores = {}
        for arm in names:
            rows = [data[learner, arm, seed] for seed in seeds]
            if not all(0 <= float(row[k]) <= 1 for row in rows for k in ("survival", "viable2")):
                raise ValueError("Invalid validation score")
            scores[arm] = tuple(fmean(float(row[k]) for row in rows) for k in ("survival", "viable2"))
        winner = choose(scores)
        winners[learner] = winner
        for arm, seed in product(names, seeds):
            if data[learner, arm, seed]["selected"] != str(int(arm == winner.name)):
                raise ValueError(f"Inconsistent selection for {learner}")
    return winners


def replay(folder, prefix, learners, arms, seeds, worlds):
    keys = ("learner", "arm", "seed")
    dims = (learners, arms, seeds)
    policies = read_grid(folder / f"{prefix}policies.csv", keys, dims)
    saved = read_grid(folder / f"{prefix}scores.csv", (*keys, "world"), (*dims, worlds))
    data = {}
    for key, row in policies.items():
        policy = np.array([int(d) for d in row["decisions"]])
        for world in worlds:
            idx = (*key, world)
            metrics = evaluate(policy, world)
            recorded = {k: float(v) for k, v in saved[idx].items()}
            if recorded.keys() != metrics.keys() or any(
                    not isfinite(v) or abs(v - metrics[k]) > 1e-9 for k, v in recorded.items()):
                raise ValueError(f"Could not reproduce {idx}")
            if world == "standard":
                recorded["survivor_effective"] = survivor_actions(policy)
            data[idx] = recorded
    print(f"Verified {len(policies)} policies and {len(data)} evaluations.", flush=True)
    return data


def aggregate(data, seeds, comparisons):
    """Build averages and contrasts in exactly the same seed order, never pooling policies."""
    columns = {}
    for learner, arm, _, world in data:
        key = (learner, arm, world)
        if key in columns:
            continue
        rows = [data[learner, arm, seed, world] for seed in seeds]
        columns[key] = {k: [row[k] for row in rows] for k in rows[0]}
    means, contrasts = {}, {}
    for key, values in columns.items():
        means[key] = {k: fmean(x) if None not in x else None for k, x in values.items()}
    for learner, arm, baseline, world in comparisons:
        left, right = columns[learner, arm, world], columns[learner, baseline, world]
        for k, x in left.items():
            if None in x or None in right[k]:
                continue
            scale = 1 if k in COUNTS else 100
            interval = paired(x, right[k])
            contrasts[learner, arm, baseline, world, k] = tuple(v * scale for v in interval)
    return means, contrasts


def export(folder, prefix, means, contrasts):
    rows = [dict(learner=l, arm=a, world=w, **m) for (l, a, w), m in means.items()]
    save(folder / f"{prefix}means.csv", rows)
    save(folder / f"{prefix}contrasts.csv", [
        dict(learner=l, arm=a, baseline=b, world=w, metric=k,
             units="count" if k in COUNTS else "pp", difference=d, low=lo, high=hi)
        for (l, a, b, w, k), (d, lo, hi) in contrasts.items()
    ])

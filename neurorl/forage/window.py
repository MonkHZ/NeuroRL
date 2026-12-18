"""Test the role of recent stress during unusually good feeding opportunities."""

import numpy as np

from . import recovery, stress
from .analysis import read_grid
from .meals import OUTPUT
from .study import save
from .world import N, STATES, WORLDS

FOLDER = OUTPUT / "window"
SEEDS = range(13100, 13196)
ARMS = ("memory", "fast", "near", "quiet", "both", "zero")


def mode(arm):
    return "normal" if arm in ("memory", "zero") else "fast"


def adapt(policy, arm):
    """Only the choice can change. Future stress still follows the actual transition."""
    if arm not in ARMS:
        raise ValueError(arm)
    zero = np.tile(policy[:N], stress.LEVELS)
    if arm == "zero":
        return zero
    if arm in ("memory", "fast"):
        return policy
    allowed = [s.rich and s.energy <= 4 and s.health >= 2 and
               (arm == "both" or bool(s.near) == (arm == "near")) for s in STATES]
    return np.where(np.tile(allowed, stress.LEVELS), zero, policy)


def train(folder=FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        policy = stress.learn(seed)[stress.VARIANTS.index("memory")]
        rows.append(dict(seed=seed, decisions="".join(map(str, policy))))
    save(folder/"policies.csv", rows)


def evaluate(folder=FOLDER):
    records = read_grid(folder/"policies.csv", ("seed",), (SEEDS,))
    frozen, scores = {}, []
    for seed in SEEDS:
        p = np.array(list(records[seed,]["decisions"]), dtype=int)
        if p.shape != (stress.SIZE,) or p.min() < 0 or p.max() > 3:
            raise ValueError("Invalid memory policy")
        for arm in ARMS:
            current = frozen[seed, arm] = adapt(p, arm)
            for world in WORLDS:
                metrics = recovery.evaluate(current, mode(arm), world, baseline=p)
                scores.append(dict(seed=seed, arm=arm, world=world, **metrics))
    save(folder/"scores.csv", scores)
    recovery.diversity(frozen, folder, seeds=SEEDS, arms_test=ARMS, mode_for=mode)
    return recovery.summarize(folder, seeds=SEEDS, arms_test=ARMS,
                              comparisons=lambda arm: [] if arm == "fast" else ["fast"])

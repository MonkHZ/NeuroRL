"""Exact first-action interventions and an additive account of the full survival gap."""

from collections import defaultdict

import numpy as np

from .. import RESULTS
from . import stress, timing
from .evaluation import population
from .study import save
from .world import ACTIONS, HORIZON, KILLED, N, STARTS, STARVED, STATES

OUTPUT = RESULTS / "recovery"
SIZE = stress.SIZE


def operator(policy):
    """Forward propagation and backward evaluation for one fixed action in each state."""
    src, dst, p = stress.edges("standard")
    used = policy[src//4] == src % 4
    i, j, w = src[used]//4, dst[used], p[used]
    terminal = population("standard")[0][np.arange(SIZE) % N, policy][:, [STARVED, KILLED]]

    def forward(x):
        return np.bincount(j, w*x[i], minlength=SIZE)

    def backward(v):
        return terminal + np.stack([np.bincount(i, w*v[j, k], minlength=SIZE)
                                    for k in range(2)], axis=1)

    return forward, backward


def diagnose(policy, horizon=HORIZON):
    """The last two dimensions of each effect are changes in starvation and injury death."""
    zero = np.tile(policy[:N], stress.LEVELS)
    different = policy != zero
    skip = (policy >= 2) & (zero < 2)
    forward, actual = operator(policy)
    _, alternative = operator(zero)
    m = np.zeros(SIZE)
    m[list(STARTS)] = 1/len(STARTS)
    start = m.copy()
    # Unrestricted visits and visits with no previous switch or no previous skipped attempt.
    mass = np.zeros((3, horizon, SIZE))
    mass[:, 0] = m
    for t in range(1, horizon):
        mass[0, t] = forward(mass[0, t-1])
        mass[1, t] = forward(mass[1, t-1] * ~different)
        mass[2, t] = forward(mass[2, t-1] * ~skip)
    live = np.zeros((SIZE, 2))
    calm = live.copy()
    gains = np.zeros((3, SIZE, 2))
    for t in reversed(range(horizon)):
        next_live = actual(live)
        next_calm = alternative(calm)
        # For the full decomposition use the zero-readout continuation.
        gains[0] += mass[0, t, :, None] * (next_calm - actual(calm))
        # The alternative is used for just one turn in the two first-event interventions.
        once = alternative(live) - next_live
        gains[1] += mass[1, t, :, None] * once
        gains[2] += (mass[2, t]*skip)[:, None] * once
        live, calm = next_live, next_calm
    gap = start @ (calm - live)
    if not np.allclose(gains[0].sum(axis=0), gap, rtol=0, atol=1e-10):
        raise ArithmeticError("Decomposition does not reconstruct both causes of death")
    mass[1] *= different
    mass[2] *= skip
    return mass, gains, 1 - (start @ live).sum(), 1 - (start @ calm).sum()


def rows_for_policy(seed, policy):
    mass, gains, actual, calm = diagnose(policy)
    zero = np.tile(policy[:N], stress.LEVELS)
    weights = mass.sum(axis=1)
    turns = (mass * np.arange(1, HORIZON+1)[None, :, None]).sum(axis=1)
    food = population("standard")[1][np.arange(SIZE) % N, zero, 0]
    fields = ("all", "first", "first_skip")
    totals = dict(seed=seed, memory=float(actual), zero=float(calm))
    records = []
    for z in np.flatnonzero((policy != zero) & (weights[0] > 0)):
        a, b = policy[z], zero[z]
        kind = ("skip" if a >= 2 and b < 2 else "prompt" if a < 2 and b >= 2 else
                "food_swap" if a < 2 else "defense_swap")
        state = STATES[z % N]
        record = dict(seed=seed, kind=kind, state=int(z % N), load=int(z//N),
                      **state._asdict(), actual=ACTIONS[a], alternative=ACTIONS[b])
        for k, label in enumerate(fields):
            record[label] = float(weights[k, z])
            record[label + "_turn_sum"] = float(turns[k, z])
            record[label + "_food"] = float(weights[k, z]*food[z]) if kind == "skip" else 0.
            record[label + "_starvation"] = float(gains[k, z, 0])
            record[label + "_injuries"] = float(gains[k, z, 1])
            record[label + "_survival"] = float(-gains[k, z].sum())
        records.append(record)
    for label in fields:
        for suffix in ("", "_turn_sum", "_food", "_starvation", "_injuries", "_survival"):
            key = label + suffix
            totals[key] = sum(r[key] for r in records)
    return records, totals


def run(folder=OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)
    _, policies = timing.verified_policies()
    records, summary = [], []
    for seed in timing.TEST:
        rows, totals = rows_for_policy(seed, policies[seed, "memory"])
        records.extend(rows)
        summary.append(totals)
    save(folder / "decisions.csv", records)
    save(folder / "diagnosis.csv", summary)
    groups = defaultdict(lambda: np.zeros(7))
    fields = ("all", "all_survival", "first", "first_survival", "first_skip",
              "first_skip_food", "first_skip_survival")
    for row in records:
        index = [("kind", row["kind"]), ("pair", row["actual"] + " to " + row["alternative"])]
        if row["kind"] == "skip":
            index.extend((k, str(row[k])) for k in ("near", "energy", "health", "rich", "patch", "load"))
        values = np.array([row[k] for k in fields])
        for key in index:
            groups[key] += values/len(timing.TEST)
    save(folder / "breakdown.csv", [dict(factor=k, value=v, **dict(zip(fields, x.tolist(), strict=True)))
                                    for (k, v), x in sorted(groups.items())])
    return summary


def intervals(summary, folder=OUTPUT):
    """Resample the complete seed, preserving the ratio denominators."""
    draws = np.random.default_rng(12409).integers(len(summary), size=(4000, len(summary)))
    rows = []
    for event in ("first", "first_skip"):
        keys = [event + k for k in ("", "_turn_sum", "_food", "_survival", "_starvation", "_injuries")]
        values = np.array([[r[k] for k in keys] for r in summary])
        means = values.mean(axis=0)
        reps = values[draws].mean(axis=1)
        for conditional in (False, True):
            x = means/means[0] if conditional else means
            samples = reps/reps[:, [0]] if conditional else reps
            lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
            for k, name in enumerate(("event", "turn", "food", "survival", "starvation", "injuries")):
                if (conditional and name == "event") or (not conditional and name in ("turn", "food")):
                    continue
                if name == "food" and event == "first":
                    continue
                rows.append(dict(event=event, scope="reached" if conditional else "all", metric=name,
                                 mean=float(x[k]), low=float(lo[k]), high=float(hi[k])))
    save(folder/"interventions.csv", rows)
    return rows

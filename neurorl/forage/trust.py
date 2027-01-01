"""Evaluate the frozen Colab gates on held-out, hidden switch schedules."""

import csv

import numpy as np

from .. import RESULTS
from .confidence import PRIMARY, RELIABILITY, TRIALS, Belief, Model, decode, schedule
from .routes import RIDGE, successful
from .routes_train import A
from .study import save
from .trust_train import (CONTEXT_GRID, CONTEXTS, GATES, TRUST_SEEDS, advance_history,
                          context, proposals, transition)
from .world import HORIZON, KILLED, N, STARTS, STARVED

FOLDER = RESULTS / "trust"
ARMS = (*GATES, "split", "joint", "neither", "fixed", "survival")
COMPARISONS = ("split", "joint", "confidence", "neither")
MARGINS = dict(survival=0., diversity=-.01, stable=-.005)
LEVEL_NAMES = dict(confidence=("below60", "60to70", "70plus"), energy=tuple("123456"),
                   danger=("0", "1to2", "3to4"), elapsed=("never", "1to3", "4to9", "10plus"))


def read_gates(row):
    for name in GATES:
        if len(row[name]) != 2*CONTEXTS or set(row[name])-set("01"):
            raise ValueError(f"Invalid trust gate {name}")
    return np.array([list(row[name]) for name in GATES]) == "1"


def first_difference(history, state):
    """Describe paired outcomes by their first disagreement, including all later effects."""
    full, split = history[:, 0], history[:, len(GATES)]
    # Recorded tail actions for dead paths are placeholders. Until the first
    # difference, shared physics and resets guarantee identical live/dead states.
    different = full != split
    t = different.argmax(axis=0)
    col = np.arange(len(t))
    a, b = full[t, col], split[t, col]
    changed = different.any(axis=0)
    if not np.array_equal(changed, (a >= RIDGE) ^ (b >= RIDGE)):
        raise AssertionError("First change must start or cancel a crossing")
    label = np.where(changed, np.where(a >= RIDGE, b, 3+a), 6)
    full_state, split_state = state[0], state[len(GATES)]
    if (full_state[~changed] != split_state[~changed]).any():
        raise AssertionError("Identical actions diverged in paired physics")
    for k, name in enumerate(("leave_gather", "leave_hunt", "leave_shelter", "keep_gather",
                              "keep_hunt", "keep_shelter", "identical")):
        keep = label == k
        f, s = full_state[keep], split_state[keep]
        yield dict(first=name, episodes=int(keep.sum()),
                   saved=int(((f < N) & (s >= N)).sum()), cost=int(((s < N) & (f >= N)).sum()),
                   full_starved=int((f == STARVED).sum()), split_starved=int((s == STARVED).sum()),
                   full_killed=int((f == KILLED).sum()), split_killed=int((s == KILLED).sum()))


def evaluate(row, mode, trials, paired=None, *, gate_map=None, offset=0):
    """Report branch behavior on the full gate's paths as well as independent lives."""
    if trials < 2 or trials % 2:
        raise ValueError("Need balanced starting routes")
    table, model = decode(row), Model.read(row)
    if gate_map is None:
        arms, gates = ARMS, read_gates(row)
    else:
        if paired is not None:
            raise ValueError("First differences use the primary arm order")
        arms = (*gate_map, *ARMS[len(GATES):])
        gates = np.stack(list(gate_map.values()))
    n = len(STARTS)*trials
    flips, rng = schedule(int(row["seed"])+offset, mode, n)
    favored = np.tile(np.repeat([True, False], trials//2), len(STARTS))
    shape = (len(arms), n)
    state = np.broadcast_to(np.repeat(STARTS, trials).astype(np.int16), shape)
    z, recent, elapsed = np.zeros((3, *shape), dtype=np.int16)
    memory = Belief(model, shape)
    history = np.empty((HORIZON, *shape), dtype=np.int8)
    visits = np.zeros((9, len(arms)), dtype=np.int64)
    exposure = np.zeros(2*CONTEXTS, dtype=np.int64)
    g = len(gates)
    for turn in range(1, HORIZON+1):
        favored ^= flips[turn]
        live = state < N
        physical = np.where(live, state, 0)
        near = physical % 2 == 1
        forecast = memory.forecast()
        kept, base, split, joint = proposals(table, physical, z, forecast)
        disputed = split != joint
        i, j = np.nonzero(disputed[:g])
        key = context(physical[i, j], forecast[i, j], recent[i, j], elapsed[i, j])
        key += CONTEXTS*(joint[i, j] < RIDGE)
        # Evaluate every learned gate on the exact same situations visited by full.
        exposure += np.bincount(key[i == 0], minlength=2*CONTEXTS)
        act = split.copy()
        act[i, j] = np.where(gates[i, key], joint[i, j], split[i, j])
        act[g+1] = joint[g+1]
        act[g+2] = base[g+2]
        act[g+3] = table["fixed"][physical[g+3]]
        act[g+4] = table["survival"][physical[g+4]]
        history[turn-1] = act

        cross = near & (act >= RIDGE)
        accepted = disputed & (act == joint)
        for k, event in enumerate((near, cross, cross & ((act == RIDGE) == favored),
                                   live & (act < 2), disputed, accepted,
                                   accepted & (joint >= RIDGE), accepted & (split < 2),
                                   accepted & (joint < 2))):
            visits[k] += event.sum(axis=1)
        state, z, cleared = transition(state, physical, kept, act, memory, favored,
                                       RELIABILITY[mode], rng.random((4, n)))
        recent, elapsed = advance_history(recent, elapsed, near, cleared)

    if paired is not None:
        paired.extend(dict(seed=int(row["seed"]), world=mode, **record)
                      for record in first_difference(history, state))
    halves = history.reshape(2, HORIZON//2, *shape)
    counts = np.stack([(halves == a).sum(axis=1, dtype=np.int16) for a in range(A)], axis=-1)
    scores = {}
    for i, name in enumerate(arms):
        live = state[i] < N
        near_n, attempts, right, feed, disputes, agree, start, lost, gained = map(int, visits[:, i])
        record = dict(survival=float(live.mean()), starvation=float((state[i] == STARVED).mean()),
                      injury=float((state[i] == KILLED).mean()), crossings=attempts/n,
                      escape_attempt=attempts/near_n, correct=right/attempts, feeding=feed/n,
                      **successful(counts[:, i], live, trials))
        if i <= g+1:
            record.update(disputes=disputes/n, accepts=agree/n, starts=start/n,
                          cancels=(agree-start)/n, skipped=lost/n, restored=gained/n)
        scores[name] = record
    return scores, exposure


def usage(world, exposure, accepted):
    """Pooled number of disputed opportunities and decisions on identical histories."""
    for direction, label in enumerate(("start", "cancel")):
        section = slice(direction*CONTEXTS, (direction+1)*CONTEXTS)
        for k, (field, names) in enumerate(LEVEL_NAMES.items()):
            for level, name in enumerate(names):
                selected = CONTEXT_GRID[:, k] == level
                yield dict(world=world, proposal=label, feature=field, level=name,
                           disputes=int(exposure[section][selected].sum()),
                           **{a: int(x[section][selected].sum())
                              for a, x in zip(GATES, accepted, strict=True)})


def decisions(intervals):
    limits = {(r["other"], r["metric"]): r["low"] for r in intervals
              if r["world"] == "primary"}
    for name in COMPARISONS:
        tests = {k: limits[name, k] > v for k, v in MARGINS.items()}
        yield dict(first="full", other=name, **tests, passed=all(tests.values()))


def summarize(folder, scores, *, prefix="", worlds=TRIALS, arms=ARMS, pairs=None):
    if pairs is None:
        pairs = [("full", name) for name in arms[1:]]
    draws = np.random.default_rng(17931).integers(len(TRUST_SEEDS), size=(6000, len(TRUST_SEEDS)))
    weights = np.array([np.bincount(x, minlength=len(TRUST_SEEDS)) for x in draws],
                       dtype=float)/len(TRUST_SEEDS)
    fields = list(scores[TRUST_SEEDS.start, PRIMARY[0], arms[0]])
    means, intervals = [], []
    for world in ("primary", *worlds):
        selected = PRIMARY if world == "primary" else [world]
        values = {}
        for arm in arms:
            sample = scores[TRUST_SEEDS.start, PRIMARY[0], arm]
            values[arm] = {k: np.mean([[scores[s, w, arm][k] for w in selected]
                                      for s in TRUST_SEEDS], axis=1) for k in sample}
            means.append(dict(world=world, arm=arm,
                              **{k: float(values[arm][k].mean()) if k in sample else ""
                                 for k in fields}))
        for first, other in pairs:
            for metric, val in values[other].items():
                diff = values[first][metric]-val
                q = .05/(2*len(COMPARISONS))
                low, high = np.quantile(weights@diff, [q, 1-q])
                intervals.append(dict(world=world, first=first, other=other, metric=metric,
                                      difference=float(diff.mean()), low=float(low), high=float(high)))
    save(folder/(prefix+"summary.csv"), means)
    save(folder/(prefix+"contrasts.csv"), intervals)
    if not prefix:
        save(folder/"decisions.csv", list(decisions(intervals)))


def replay(folder=FOLDER):
    with (folder/"policies.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["seed"]) for r in rows] != list(TRUST_SEEDS):
        raise ValueError("Unexpected trust seeds")
    scores, agreements, training, paired = {}, [], [], []
    seen = {w: np.zeros(2*CONTEXTS, dtype=np.int64) for w in TRIALS}
    accepted = {w: np.zeros((len(GATES), 2*CONTEXTS), dtype=np.int64) for w in TRIALS}
    for count, row in enumerate(rows, 1):
        seed, gates = int(row["seed"]), read_gates(row)
        tally = np.array(row["paired"].split(), dtype=np.int64).reshape(2, CONTEXTS, 4)
        for direction, freq in zip(("start", "cancel"), tally, strict=True):
            dead, saved, cost, alive = map(int, freq.sum(axis=0))
            training.append(dict(seed=seed, proposal=direction, both_die=dead, saved=saved,
                                 cost=cost, both_live=alive))
        for world, trials in TRIALS.items():
            metrics, opportunities = evaluate(row, world, trials, paired)
            for arm, values in metrics.items():
                scores[seed, world, arm] = values
            seen[world] += opportunities
            accepted[world] += gates*opportunities
            agreements.append(dict(seed=seed, world=world, disputes=int(opportunities.sum()),
                                   **{name: int(opportunities[gate != gates[0]].sum())
                                      for name, gate in zip(GATES, gates, strict=True) if name != "full"}))
        if count % 12 == 0:
            print(f"Scored {count}/{len(rows)} paired seeds", flush=True)
    save(folder/"paired.csv", paired)
    save(folder/"training.csv", training)
    save(folder/"disagreements.csv", agreements)
    save(folder/"usage.csv", [r for w in TRIALS for r in usage(w, seen[w], accepted[w])])
    save(folder/"scores.csv", [dict(seed=s, world=w, arm=a, **v) for (s, w, a), v in scores.items()])
    summarize(folder, scores)


if __name__ == "__main__":
    replay()

"""Reproduce the preregistered meal-cost and veto comparisons from frozen Colab fits."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import RESULTS
from .confidence import PRIMARY, RELIABILITY, TRIALS, Belief, Model, decode, schedule
from .meals_train import COLUMNS, MEAL_SEEDS, indicators, meal_cell, paired_meals
from .routes import RIDGE, lookup, successful
from .routes_train import A
from .study import save
from .trust import MARGINS
from .trust_train import CONTEXTS, advance_history, context, proposals, transition
from .world import HORIZON, KILLED, N, STARTS, STARVED

FOLDER = RESULTS / "meals"
GATES = ("simple_veto", "learned_veto", "confidence_veto", "full", "direct", "meal",
         "direct_veto", "meal_veto", "zero_cost")
ARMS = (*GATES, "split", "joint", "neither", "fixed", "survival")
PLANNED = (("simple_veto", "split"), ("learned_veto", "split"), ("confidence_veto", "split"),
           ("simple_veto", "neither"), ("learned_veto", "simple_veto"),
           ("meal_veto", "simple_veto"), ("meal_veto", "direct_veto"),
           ("meal", "direct"), ("meal", "full"), ("meal", "simple_veto"))
EXTRA = (("learned_veto", "neither"), ("confidence_veto", "neither"),
         ("meal", "neither"), ("meal_veto", "neither"), ("meal", "split"),
         ("meal_veto", "split"), ("meal", "zero_cost"), ("meal", "meal_veto"),
         ("meal", "joint"), ("meal", "fixed"), ("meal", "survival"))


def frozen(row):
    def binary(key, length):
        if len(row[key]) != length or set(row[key])-set("01"):
            raise ValueError(f"Invalid {key} table")
        return np.array(list(row[key])) == "1"

    cost = np.array(row["cost"].split(), dtype=float).reshape(36)
    coeff = np.array(row["coeff"].split(), dtype=float).reshape(2, COLUMNS, 2)
    if not np.isfinite(coeff).all() or not np.isfinite(cost).all() or cost.reshape(6, 3, 2)[:, 2].any():
        raise ValueError("Invalid estimate")
    return (cost, coeff, binary("directions", 2), binary("full", 2*CONTEXTS),
            binary("confidence", 2*CONTEXTS))


def choices(params, code, physical, split, joint):
    """True accepts a joint change. Each row corresponds to one gate in GATES."""
    cost, coeff, supported, full, confidence = params
    cancel = joint < RIDGE
    direction = cancel.astype(int)
    stay, move = np.minimum(split, joint), np.maximum(split, joint)
    idx = indicators(code, physical, stay, move)
    scores = coeff[direction, 0] + coeff[direction[:, None], idx].sum(axis=1)
    expense = cost[meal_cell(physical, stay)]
    key = code+direction*CONTEXTS

    def accept(gain):
        return supported[direction] & np.where(cancel, gain < 0, gain > 0)

    direct = accept(scores[:, 0])
    meal = accept(scores[:, 1]-expense)
    return np.stack((cancel, cancel & full[key], cancel & confidence[key], full[key], direct,
                     meal, cancel & direct, cancel & meal, accept(scores[:, 1])))


def delay_counts(skipped, fed):
    """One record per passed-up feeding decision, including death as no later meal."""
    t, arm, path = np.nonzero(skipped[:-5])
    delay = np.zeros(len(t), dtype=np.int8)
    for lag in range(5, 0, -1):
        delay[fed[t+lag, arm, path]] = lag
    return np.bincount(6*arm+delay, minlength=6*skipped.shape[1]).reshape(-1, 6)


def first_differences(history, state):
    """Exploratory decomposition of whole-episode Meal minus Direct survival."""
    m, d = ARMS.index("meal"), ARMS.index("direct")
    changed = history[:, m] != history[:, d]
    t = changed.argmax(axis=0)
    a, b = history[t, m, np.arange(len(t))], history[t, d, np.arange(len(t))]
    varied = changed.any(axis=0)
    if not np.array_equal(varied, (a >= RIDGE) ^ (b >= RIDGE)):
        raise AssertionError("Unexpected change other than escape timing")
    if np.any(state[m, ~varied] != state[d, ~varied]):
        raise AssertionError("Identical actions diverged")
    for who, stay in (("meal", b), ("direct", a), ("neither", None)):
        for i, name in enumerate(("gather", "hunt", "shelter") if who != "neither" else ("same",)):
            keep = ~varied if who == "neither" else varied & (stay == i)
            x, y = state[m, keep], state[d, keep]
            yield dict(crossed=who, alternative=name, episodes=int(keep.sum()),
                       meal_only=int(((x < N) & (y >= N)).sum()),
                       direct_only=int(((x >= N) & (y < N)).sum()),
                       meal_starved=int((x == STARVED).sum()), direct_starved=int((y == STARVED).sum()),
                       meal_injured_fatally=int((x == KILLED).sum()),
                       direct_injured_fatally=int((y == KILLED).sum()))


def probe_choices(data, params, cell):
    """Which offers would each model accept on common held-out histories?"""
    cancel = data["cancel"]
    split = np.where(cancel, data["move"], data["stay"])
    joint = np.where(cancel, data["stay"], data["move"])
    take = choices(params, data["code"], data["physical"], split, joint)
    crossed = 2*(cancel ^ take[GATES.index("meal")]) + (cancel ^ take[GATES.index("direct")])
    for k, who in enumerate(("neither", "direct", "meal", "both")):
        for a, name in enumerate(("gather", "hunt", "shelter")):
            keep = (crossed == k) & (data["stay"] == a)
            yield dict(crossed=who, alternative=name, offers=int(keep.sum()),
                       predicted_sum=float(params[0][cell[keep]].sum()),
                       food_gain=int((data["normal"]-data["blocked"])[keep].sum()),
                       cross_gain=int((data["crossed"]-data["normal"])[keep].sum()))


def evaluate(row, mode, trials, first=None, *, gates=GATES, choose=choices,
             compare=first_differences):
    """Replay one set of timing rules alongside the same five reference policies."""
    arms = (*gates, *ARMS[len(GATES):])
    if trials < 2 or trials % 2:
        raise ValueError("Need balanced initial routes")
    params, table, model = frozen(row), decode(row), Model.read(row)
    p = lookup()[0]
    n = len(STARTS)*trials
    flips, rng = schedule(int(row["seed"]), mode, n)
    favored = np.tile(np.repeat([True, False], trials//2), len(STARTS))
    shape = (len(arms), n)
    state = np.broadcast_to(np.repeat(STARTS, trials).astype(np.int16), shape)
    z, recent, elapsed = np.zeros((3, *shape), dtype=np.int16)
    memory = Belief(model, shape)
    history = np.empty((HORIZON, *shape), dtype=np.int8)
    skipped, fed = np.zeros((2, HORIZON, *shape), dtype=bool)
    visits = np.zeros((11, len(arms)), dtype=np.int64)
    g = len(gates)
    for t in range(HORIZON):
        favored ^= flips[t+1]
        live = state < N
        physical = np.where(live, state, 0)
        near = physical % 2 == 1
        forecast = memory.forecast()
        kept, base, split, joint = proposals(table, physical, z, forecast)
        disputed = split != joint
        i, j = np.nonzero(disputed[:g])
        code = context(physical[i, j], forecast[i, j], recent[i, j], elapsed[i, j])
        decisions = choose(params, code, physical[i, j], split[i, j], joint[i, j])
        act = split.copy()
        act[i, j] = np.where(decisions[i, np.arange(len(i))], joint[i, j], split[i, j])
        act[g+1] = joint[g+1]
        act[g+2] = base[g+2]
        act[g+3] = table["fixed"][physical[g+3]]
        act[g+4] = table["survival"][physical[g+4]]
        history[t] = act
        cross = near & (act >= RIDGE)
        changed = disputed & (act == joint)
        start = changed & cross
        skipped[t] = start & (split < 2)
        for k, event in enumerate((near, cross, cross & ((act == RIDGE) == favored),
                                   live & (act < 2), disputed, start, changed & ~cross,
                                   changed & (act < 2), start & (split == 0),
                                   start & (split == 1), start & (split == 2))):
            visits[k] += event.sum(axis=1)
        draws = rng.random((4, n))
        state, z, cleared = transition(state, physical, kept, act, memory, favored,
                                       RELIABILITY[mode], draws)
        fed[t] = (state < N) & (act < 2) & (draws[0] < p[0, physical*A+act])
        recent, elapsed = advance_history(recent, elapsed, near, cleared)
    if first is not None:
        first.extend(dict(seed=int(row["seed"]), world=mode, **r)
                     for r in compare(history, state))
    halves = history.reshape(2, HORIZON//2, *shape)
    counts = np.stack([(halves == a).sum(axis=1, dtype=np.int16) for a in range(A)], axis=-1)
    scores = {}
    for i, name in enumerate(arms):
        live = state[i] < N
        near_n, attempts, right, feed, disputes, starts, cancels, restored, gather, hunt, shelter = (
            map(int, visits[:, i]))
        record = dict(survival=float(live.mean()), starvation=float((state[i] == STARVED).mean()),
                      injury=float((state[i] == KILLED).mean()), crossings=attempts/n,
                      escape_attempt=attempts/near_n, correct=right/attempts,
                      feeding=feed/n, meals=int(fed[:, i].sum())/n,
                      **successful(counts[:, i], live, trials))
        if i <= g+1:
            record.update(disputes=disputes/n, starts=starts/n, cancels=cancels/n,
                          skipped=(gather+hunt)/n, restored=restored/n,
                          leave_gather=gather/n, leave_hunt=hunt/n, leave_shelter=shelter/n)
        scores[name] = record
    return scores, delay_counts(skipped[:, :g+2], fed[:, :g+2])


def probe_data(row, mode, trials=128):
    """Separate split trajectories in the same test law. Outcomes never reach policies."""
    n = len(STARTS)*trials
    flips, rng = schedule(int(row["seed"]), mode, n, probes=True)
    initial = np.tile(np.repeat([True, False], trials//2), len(STARTS))
    favored = initial ^ (np.cumsum(flips[1:], axis=0) % 2 == 1)
    world = (np.full(n, RELIABILITY[mode]), favored, rng.random((HORIZON, 4, n)))
    return paired_meals(row, world)


def probes(row, mode, trials=128, selected=None):
    data = probe_data(row, mode, trials)
    params = frozen(row)
    cost = params[0]
    cell = meal_cell(data["physical"], data["stay"])
    if selected is not None:
        selected.extend(dict(seed=int(row["seed"]), world=mode, **r)
                        for r in probe_choices(data, params, cell))
    effect = data["normal"]-data["blocked"]
    counts = np.bincount(3*cell+effect+1, minlength=108).reshape(36, 3)
    for k, (loss, tie, win) in enumerate(counts):
        energy, food, rich = np.unravel_index(k, (6, 3, 2))
        yield dict(seed=int(row["seed"]), world=mode, energy=int(energy)+1,
                   action=("gather", "hunt", "shelter")[food], rich=int(rich),
                   predicted=float(cost[k]), worse=int(loss), equal=int(tie), better=int(win))


def score_seed(row):
    metrics, delays, checks, first, selected = {}, [], [], [], []
    seed = int(row["seed"])
    for world, trials in TRIALS.items():
        results, counts = evaluate(row, world, trials, first)
        for arm, values in results.items():
            metrics[seed, world, arm] = values
        for arm, group in zip(ARMS[:len(GATES)+2], counts, strict=True):
            delays.append(dict(seed=seed, world=world, arm=arm, no_meal=int(group[0]),
                               **{f"lag{k}": int(group[k]) for k in range(1, 6)}))
        if world in PRIMARY:
            checks.extend(probes(row, world, selected=selected))
    return metrics, delays, checks, first, selected


def decisions(intervals, planned=PLANNED):
    lower = {(r["first"], r["other"], r["metric"]): r["low"] for r in intervals
             if r["world"] == "primary"}
    for a, b in planned:
        flags = {m: lower[a, b, m] > threshold for m, threshold in MARGINS.items()}
        yield dict(first=a, other=b, **flags, passed=all(flags.values()))


def summarize(folder, scores, *, seeds=MEAL_SEEDS, arms=ARMS, planned=PLANNED,
              extra=EXTRA, bootstrap_seed=18931):
    n = len(seeds)
    draws = np.random.default_rng(bootstrap_seed).integers(n, size=(12000, n))
    weights = np.array([np.bincount(x, minlength=n) for x in draws], dtype=float)/n
    q = .05/(2*len(planned))
    fields = list(scores[seeds.start, PRIMARY[0], arms[0]])
    means, intervals = [], []
    for world in ("primary", *TRIALS):
        selected = PRIMARY if world == "primary" else [world]
        values = {}
        for arm in arms:
            sample = scores[seeds.start, PRIMARY[0], arm]
            values[arm] = {k: np.mean([[scores[s, w, arm][k] for w in selected]
                                       for s in seeds], axis=1) for k in sample}
            means.append(dict(world=world, arm=arm,
                              **{k: float(values[arm][k].mean()) if k in sample else ""
                                 for k in fields}))
        for first, other in (*planned, *extra):
            keys = list(values[other])
            diff = np.stack([values[first][k]-values[other][k] for k in keys], axis=1)
            lo, hi = np.quantile(weights@diff, [q, 1-q], axis=0)
            for k, d, l, h in zip(keys, diff.mean(axis=0), lo, hi, strict=True):
                intervals.append(dict(world=world, first=first, other=other, metric=k,
                                      difference=float(d), low=float(l), high=float(h)))
    save(folder/"summary.csv", means)
    save(folder/"contrasts.csv", intervals)
    save(folder/"decisions.csv", list(decisions(intervals, planned)))


def replay(folder=FOLDER, workers=1):
    with (folder/"policies.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["seed"]) for r in rows] != list(MEAL_SEEDS):
        raise ValueError("Unexpected seed list")
    scores, delays, checks, first, selected = {}, [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (metrics, times, probe, pairs, offers) in enumerate(pool.map(score_seed, rows), 1):
            scores.update(metrics)
            delays.extend(times)
            checks.extend(probe)
            first.extend(pairs)
            selected.extend(offers)
            if i % 16 == 0:
                print(f"Scored {i}/{len(rows)} seed sets", flush=True)
    save(folder/"scores.csv", [dict(seed=s, world=w, arm=a, **v) for (s, w, a), v in scores.items()])
    save(folder/"delays.csv", delays)
    save(folder/"probes.csv", checks)
    save(folder/"first.csv", first)
    save(folder/"offers.csv", selected)
    summarize(folder, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    replay(workers=parser.parse_args().workers)

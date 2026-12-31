"""Replay the exported Colab policies on unannounced changes to the escape routes."""

import csv
from functools import lru_cache

import numpy as np

from .. import RESULTS
from .routes_train import A, ALL, CHECKS, FACTORIAL, ROWS, SEEDS, SIZE, VALIDATION, physics
from .strategies import disagreement, path_scores
from .stress import next_load
from .study import save
from .world import HORIZON, KILLED, N, STARTS, STARVED, STATES

FOLDER = RESULTS / "routes"
ARMS = FACTORIAL + CHECKS + ("inverted", "perfect")
MODES = ("switch", "constant", "noisy")
FOLLOW = FACTORIAL + ("substitute", "last")
RIDGE, WOODS = 3, 4
FAST = ARMS.index("fast")
INTERVAL = 1 - .05/3


def load(folder=FOLDER):
    with (folder/"policies.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [int(row["seed"]) for row in rows] != [*VALIDATION, *SEEDS]:
        raise ValueError("Missing, repeated or unexpected route policy seeds")
    return {int(row["seed"]): row for row in rows}


def policies(row):
    decoded = {}
    for name in (*FACTORIAL, "pooled", "aware", *CHECKS[1:]):
        alphabet = "01" if name in FACTORIAL else "01234"
        if len(row[name]) != ALL or not set(row[name]) <= set(alphabet):
            raise ValueError("Malformed policy")
        table = np.array(list(row[name]), dtype=np.int16)
        if name in ("pooled", "neither", "action", "survival", "fixed"):
            if not np.all(table.reshape(3, SIZE) == table[:SIZE]):
                raise ValueError("Route information in a blind table")
        if name in FACTORIAL and table.reshape(3, 4, N)[:, 0].any():
            raise ValueError("Reset at zero stress")
        decoded[name] = table

    actions, resets = [], []
    pattern = np.arange(ALL)
    for arm in ARMS:
        base = "both" if arm in ("inverted", "perfect") else arm
        if base in FACTORIAL:
            actor = decoded["aware" if base in ("both", "action") else "pooled"]
            clear = decoded[base].astype(bool)
        else:
            actor = decoded["pooled" if base == "fast" else base]
            clear = np.zeros(ALL, bool)
        incoming = pattern
        if arm == "inverted":
            incoming = pattern.reshape(3, SIZE)[[0, 2, 1]].ravel()
        reset = clear[incoming]
        effective = incoming - (incoming//N % 4)*N*reset
        actions.append(actor[effective])
        resets.append(reset)
    return np.stack(actions), np.stack(resets)


@lru_cache(maxsize=1)
def lookup():
    # Generate successor loads independently of the latent route. Death stays absorbing.
    p, d, _ = physics()
    loads = np.zeros((4, ROWS, 16), dtype=np.int16)
    for z in range(4):
        for r, j in zip(*np.nonzero(d < N), strict=True):
            loads[z, r, j] = next_load(z, STATES[r//A], r % A, STATES[d[r, j]])
    return p.T.copy(), d.astype(np.int16), loads


def schedule(seed, trials, mode):
    """The hidden schedule is used for physics and diagnostics only."""
    if mode not in MODES or trials % 2 or trials < 2:
        raise ValueError("Invalid schedule")
    rng = np.random.default_rng(seed+800000)
    n = trials*len(STARTS)
    initial = np.tile(np.repeat([1, 2], trials//2), len(STARTS)).astype(np.int16)
    flips = np.stack((rng.integers(14, 24, n), rng.integers(35, 47, n)))
    if mode == "constant":
        flips.fill(HORIZON+1)
    return initial, flips, rng


def restricted(row):
    """Change only the identity of an already selected escape, holding reset fixed."""
    actions, resets = policies(row)
    index = np.arange(ALL)
    kept = index - ((index//N) % 4)*N*resets[0]
    suggested = np.array(list(row["aware"]), dtype=np.int16)[kept]
    near = np.array([s.near for s in STATES], dtype=bool)[index % N]
    eligible = near & (actions[0] >= RIDGE)
    substitute = np.where(eligible & (suggested >= RIDGE), suggested, actions[0])
    last = np.where(eligible & (index >= SIZE), index//SIZE+2, actions[0])
    return (np.vstack([actions[:4], substitute, last]).astype(np.int16),
            resets[[0, 1, 2, 3, 0, 0]])


def simulate(row, seed, mode, trials, follow=False):
    actions, resets = restricted(row) if follow else policies(row)
    groups = len(actions)
    p, dest, loads = lookup()
    initial, flips, rng = schedule(seed, trials, mode)
    n = len(initial)
    hidden = initial.copy()
    state = np.broadcast_to(np.repeat(STARTS, trials).astype(np.int16), (groups, n))
    z = np.zeros_like(state)
    cue = np.zeros_like(state)
    group = np.arange(groups)[:, None]
    good = .75 if mode == "noisy" else .94
    history = np.empty((HORIZON, groups, n), dtype=np.int8)
    visits = np.zeros((6, groups), dtype=np.int64)
    # Track first events over the eight turns following each reversal.
    wrong = np.zeros((2, groups, n), dtype=bool)
    exposed = np.zeros_like(wrong)
    times = np.full((3, 2, groups, n), 9, dtype=np.int16)
    for turn in range(1, HORIZON+1):
        flip = (flips == turn).any(axis=0)
        hidden[flip] = 3-hidden[flip]
        live = state < N
        near = live & (state % 2 == 1)
        incoming = np.where(live, state, 0) + z*N
        index = incoming + cue*SIZE
        # Only the final, explicitly privileged diagnostic receives the hidden label.
        if not follow:
            index[-1] = incoming[-1]+hidden*SIZE
        a = actions[group, index]
        reset = resets[group, index]
        history[turn-1] = a
        cross = near & (a >= RIDGE)
        hit_route = a == hidden+2
        for i, event in enumerate((live, live & reset, near, cross, cross & hit_route,
                                   cross & (a == RIDGE))):
            visits[i] += event.sum(axis=1)
        r = (incoming % N)*A + a
        u = rng.random((4, n))
        stay = np.where(cross, np.where(hit_route, 1-good, good), p[2, r])
        threat = u[2] < stay
        hurt = u[1] < p[1, r]
        j = 8*(u[0] < p[0, r]) + 4*hurt + 2*threat + (u[3] < p[3, r])
        state = np.where(live, dest[r, j], state)
        alive = state < N
        z = loads[np.where(reset, 0, z), r, j]
        if not follow:
            z[FAST, ~threat[FAST] & ~hurt[FAST]] = 0
        previous = cue
        cue = np.where(cross & alive, 1+((a-RIDGE) ^ threat), previous)
        for k in range(2):
            lag = turn-flips[k]+1
            valid = (lag >= 1) & (lag <= 8)
            if not valid.any():
                continue
            wrong[k] |= live & (lag == 1) & (previous != hidden)
            exposed[k] |= near & (lag == 1)
            fix, escape, feed = times[:, k]
            # A feeding attempt can occur only after a previous transition to safety.
            np.minimum(feed, lag, out=feed, where=valid & exposed[k] & live & (escape < lag) & (a < 2))
            np.minimum(escape, lag, out=escape, where=valid & exposed[k] & alive & ~threat)
            np.minimum(fix, lag, out=fix, where=valid & wrong[k] & alive & (cue == hidden))
    return history, state, visits, wrong, exposed, times


def successful(counts, alive, trials):
    """Stratify by physical start and initial hidden route, then weight strata equally."""
    groups = len(STARTS)*2
    split = counts.reshape(2, groups, trials//2, A)
    scores = []
    for j, good in enumerate(alive.reshape(groups, trials//2)):
        halves = split[:, j][:, good, :]
        combined = halves[:, :, :4].copy()
        combined[:, :, 3] += halves[:, :, 4]
        one = path_scores(combined)
        # Additional score distinguishes ridge-dominant, tied, woods-dominant and no moves.
        ridge, woods = halves[:, :, 3:].sum(axis=0).T
        labels = np.where(ridge+woods == 0, 3, 1+np.sign(ridge-woods))
        one["route_variety"] = disagreement(labels)
        scores.append(one)
    return {k: float(np.mean([r[k] for r in scores])) for k in scores[0]}


def evaluate(row, seed, mode, trials, follow=False):
    names = FOLLOW if follow else ARMS
    groups = len(names)
    history, state, visits, wrong, exposed, times = simulate(row, seed, mode, trials, follow)
    halves = history.reshape(2, HORIZON//2, groups, -1)
    counts = np.stack([(halves == a).sum(axis=1, dtype=np.int16) for a in range(A)], axis=-1)
    results, latency = {}, []
    for i, name in enumerate(names):
        live = state[i] < N
        total, resets, near, cross, right, ridge = map(int, visits[:, i])
        if not cross:
            raise ArithmeticError("No crossings to evaluate")
        metrics = dict(survival=float(live.mean()), starvation=float((state[i] == STARVED).mean()),
                       injury=float((state[i] == KILLED).mean()), resets=resets/total,
                       crossings=cross/len(live), ridge=ridge/cross, correct=right/cross,
                       escape_attempt=cross/near,
                       **successful(counts[:, i], live, trials))
        results[name] = metrics
        if mode != "constant":
            record = dict(seed=seed, world=mode, arm=name)
            for j, event in enumerate(("correct", "safe", "feed")):
                eligible = (wrong if j == 0 else exposed)[:, i]
                elapsed = times[j, :, i][eligible]
                record[event+"_n"] = len(elapsed)
                record[event+"_by8"] = float((elapsed <= 8).mean())
                record[event+"_turns"] = float(np.minimum(elapsed, 8).mean())
            latency.append(record)
    return results, latency

def summarize(rows, folder, follow=False):
    names = FOLLOW if follow else ARMS
    prefix = 'restricted_' if follow else ''
    draws = np.random.default_rng(15841).integers(len(SEEDS), size=(6000, len(SEEDS)))
    lo = (1-INTERVAL)*50
    means, intervals = [], []
    fields = list(rows[SEEDS.start, MODES[0], ARMS[0]])
    pairs = [(a, "neither") for a in names[1:]]
    if follow:
        pairs.extend([("substitute", "action"), ("last", "action"), ("substitute", "last")])
    else:
        pairs.extend([("both", "action"), ("both", "stress"), ("both", "inverted"),
                      ("survival_route", "survival"), ("fixed_route", "fixed")])
    for mode in MODES:
        values = {a: np.array([[rows[s, mode, a][f] for f in fields] for s in SEEDS]) for a in names}
        for name, v in values.items():
            means.append(dict(world=mode, arm=name, **dict(zip(fields, v.mean(axis=0).tolist()))))
        for a, b in pairs:
            delta = values[a]-values[b]
            limits = np.percentile(delta[draws].mean(axis=1), [lo, 100-lo], axis=0)
            for i, field in enumerate(fields):
                intervals.append(dict(world=mode, arm=a, baseline=b, metric=field,
                                      delta=float(delta[:, i].mean()), low=float(limits[0, i]),
                                      high=float(limits[1, i])))
    save(folder/(prefix+"means.csv"), means)
    save(folder/(prefix+"contrasts.csv"), intervals)


def restricted_replay(learned, original, folder):
    from .strategies import matching

    outcomes = {}
    for s in SEEDS:
        for mode in MODES:
            v, _ = evaluate(learned[s], s+1000000, mode, 512 if mode == "switch" else 256, True)
            for name, record in v.items():
                outcomes[s, mode, name] = record
    save(folder/"restricted_scores.csv", [dict(seed=s, world=w, arm=a, **m)
                                         for (s, w, a), m in outcomes.items()])
    summarize(outcomes, folder, follow=True)
    # Match on the independent follow-up paths and score the original paths.
    draws = np.random.default_rng(15842).integers(len(SEEDS), size=(2000, len(SEEDS)))
    rows = []
    fields = ("survival", "diversity", "stable", "alternate", "distance", "route_variety")
    for name in FACTORIAL[1:]:
        groups = (name, "neither")
        survival = np.array([[outcomes[s, "switch", a]["survival"] for s in SEEDS]
                             for a in groups])
        values = np.array([[[original[s, "switch", a][k] for k in fields] for s in SEEDS]
                           for a in groups])
        overlap, weights = matching(*survival, .005)
        means = (weights[:, :, None]*values).sum(axis=1)
        estimates = []
        for draw in draws:
            _, w = matching(*survival[:, draw], .005)
            x, y = (w[:, :, None]*values[:, draw]).sum(axis=1)
            estimates.append(x-y)
        limits = np.percentile(estimates, [2.5, 97.5], axis=0)
        for j, metric in enumerate(fields):
            x, y = means[:, j]
            rows.append(dict(arm=name, overlap=overlap, metric=metric, candidate=float(x),
                             neither=float(y), delta=float(x-y), low=float(limits[0, j]),
                             high=float(limits[1, j])))
    save(folder/"matched.csv", rows)


def replay(folder=FOLDER):
    learned = load(folder)
    validation = []
    for s in VALIDATION:
        v, _ = evaluate(learned[s], s, "switch", 512)
        validation.append(dict(seed=s, **v["both"]))
    save(folder/"validation.csv", validation)
    results, latency = {}, []
    for i, seed in enumerate(SEEDS, 1):
        for mode in MODES:
            v, clock = evaluate(learned[seed], seed, mode, 512 if mode == "switch" else 256)
            for name, record in v.items():
                results[seed, mode, name] = record
            latency.extend(clock)
        if i % 16 == 0:
            print(f"Replayed {i} of {len(SEEDS)} paired policy sets", flush=True)
    save(folder/"scores.csv", [dict(seed=s, world=w, arm=a, **metrics)
                               for (s, w, a), metrics in results.items()])
    save(folder/"reversals.csv", latency)
    summarize(results, folder)
    restricted_replay(learned, results, folder)


if __name__ == "__main__":
    replay()

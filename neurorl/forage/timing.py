"""Separate stress during training from reading the trace during evaluation."""

from itertools import product

import numpy as np

from .. import RESULTS
from . import stress
from .analysis import read_grid
from .evaluation import population
from .stress import LEVELS, SIZE
from .strategies import path_scores, simulate
from .study import save
from .train import batch, fitted
from .world import ARMS, HORIZON, KILLED, N, STARTS, STARVED, STATES, WORLDS

OUTPUT = RESULTS / "timing"
VALIDATION = range(10100, 10116)
TEST = range(11100, 11164)
GRID = tuple(i/40 for i in range(21)) + (.75, 1.)
TRAINING = ("alarm", "memory", "constant")
READOUT = ("true", "zero", "shuffled")
NEAR = np.tile([bool(s.near) for s in STATES], LEVELS)
REST = np.tile([not s.near and s.health == 3 for s in STATES], LEVELS)
ALARM = stress.penalties()[:N*4, 1]
UNIT = (stress.penalties()[:N*4, 2] - ALARM)*2


def constant_policies(seed, coefficients):
    """With a fixed coefficient all four copies of a state have identical values."""
    transitions, base = batch(seed, (ARMS[-1],))
    reward = base - ALARM[:, None] - UNIT[:, None] * np.array(coefficients)
    return np.tile(fitted((transitions, reward)), (1, LEVELS))


def memory_policy(seed):
    return stress.learn(seed)[stress.VARIANTS.index("memory")]


def distribute(mass, fractions):
    """Reassign the signal without changing the underlying physical-state probabilities."""
    physical = mass.reshape(LEVELS, N).sum(axis=0)
    return (fractions[:, None] * physical).ravel()


def measure(policy, world, coefficient=None, shuffle=None):
    """Propagate live and post-clearance occupancy, optionally decoupling load and state."""
    source, target, prob = stress.edges(world)
    selected = policy[source//4] == source % 4
    i, j, p = source[selected]//4, target[selected], prob[selected]
    clears = NEAR[i] & ~NEAR[j]
    continues = ~NEAR[i] & ~NEAR[j] & (policy[i] >= 2)
    delayed = np.zeros(SIZE)
    mass = np.zeros(SIZE)
    mass[list(STARTS)] = 1/len(STARTS)
    visits = np.zeros(SIZE)
    profile = np.empty((HORIZON, LEVELS))
    clearances = waiting = 0.
    for t in range(HORIZON):
        if not mass.any():
            # No remaining decisions. A normalized placeholder keeps this a valid donor profile.
            profile[t:] = (1., 0., 0., 0.)
            break
        if shuffle is not None:
            mass = distribute(mass, shuffle[t])
            delayed = distribute(delayed, shuffle[t])
        profile[t] = mass.reshape(LEVELS, N).sum(axis=1)/mass.sum()
        visits += mass
        waiting += delayed[policy >= 2].sum()
        flow = p*mass[i]
        mass = np.bincount(j, flow, minlength=SIZE)
        if t < HORIZON-1:
            clearances += flow[clears].sum()
            # A new threat ends this waiting spell. Only live, quiet destinations continue.
            pending = flow*clears + p*delayed[i]*continues
            delayed = np.bincount(j, pending, minlength=SIZE)
    deaths = visits @ population(world)[0][np.arange(SIZE) % N, policy][:, [STARVED, KILLED]]
    if abs(mass.sum() + deaths.sum() - 1) > 1e-9:
        raise ArithmeticError("Probability leak")
    weight = np.arange(SIZE)//N/3 if coefficient is None else coefficient
    costs = UNIT[4*(np.arange(SIZE) % N) + policy] * weight
    return dict(survival=float(mass.sum()), starvation=float(deaths[0]), injuries=float(deaths[1]),
                quiet_shelter=float(visits[REST & (policy == 2)].sum()/visits[REST].sum()),
                delay=float(waiting/clearances), cost=float(visits @ costs / visits.sum())), profile


def calibrate(folder=OUTPUT):
    rows = []
    for seed in VALIDATION:
        target = measure(memory_policy(seed), "standard")[0]["cost"]
        for c, policy in zip(GRID, constant_policies(seed, GRID), strict=True):
            cost = measure(policy, "standard", c)[0]["cost"]
            rows.append(dict(seed=seed, coefficient=c, target=target, cost=cost))
    save(folder / "calibration.csv", rows)
    return selected(folder)


def selected(folder=OUTPUT):
    data = read_grid(folder / "calibration.csv", ("seed", "coefficient"),
                     (VALIDATION, tuple(map(str, GRID))))
    differences = {}
    for c in GRID:
        rows = [data[seed, str(c)] for seed in VALIDATION]
        delta = [float(r["cost"])-float(r["target"]) for r in rows]
        if not np.isfinite(delta).all():
            raise ValueError("Invalid calibration")
        differences[c] = abs(np.mean(delta))
    return min(GRID, key=differences.get)


def train(folder=OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)
    coefficient = calibrate(folder)
    print(f"Frozen coefficient {coefficient:g}", flush=True)
    rows = []
    for seed in TEST:
        alarm, constant = constant_policies(seed, [0., coefficient])
        for name, p in zip(TRAINING, (alarm, memory_policy(seed), constant), strict=True):
            rows.append(dict(seed=seed, arm=name, coefficient=coefficient, decisions="".join(map(str, p))))
    save(folder / "policies.csv", rows)


def readouts(policy, world, coefficient):
    """A clamped policy only reads its zero block. The physical world does not change."""
    true, profile = measure(policy, world, coefficient)
    if coefficient is not None:
        if not np.array_equal(policy, np.tile(policy[:N], LEVELS)):
            raise ValueError("A constant arm unexpectedly depends on load")
        # All loads give the same action in every physical state.
        return {k: true for k in READOUT}
    zero = measure(np.tile(policy[:N], LEVELS), world, 0.)[0]
    shuffled = measure(policy, world, shuffle=profile)[0]
    return dict(true=true, zero=zero, shuffled=shuffled)


def verified_policies(folder=OUTPUT):
    coefficient = selected(folder)
    data = read_grid(folder / "policies.csv", ("seed", "arm"), (TEST, TRAINING))
    policies = {}
    for (seed, arm), row in data.items():
        p = np.array([int(x) for x in row["decisions"]])
        if float(row["coefficient"]) != coefficient or p.shape != (SIZE,) or p.max() > 3:
            raise ValueError("Invalid fitted policy")
        policies[seed, arm] = p
    return coefficient, policies


def evaluate(folder=OUTPUT):
    coefficient, policies = verified_policies(folder)
    rows, scores = [], {}
    for (seed, arm), p in policies.items():
        value = {"memory": None, "alarm": 0., "constant": coefficient}[arm]
        for world in WORLDS:
            for read, metrics in readouts(p, world, value).items():
                rows.append(dict(seed=seed, arm=arm, world=world, read=read, **metrics))
                scores[seed, arm, world, read] = metrics
    save(folder / "scores.csv", rows)
    return scores


def summarize(scores, folder=OUTPUT):
    draws = np.random.default_rng(10431).integers(len(TEST), size=(4000, len(TEST)))
    metrics = list(next(iter(scores.values())))
    contrasts, means = [], []
    for world in WORLDS:
        values = {}
        for arm, read in product(TRAINING, READOUT):
            x = np.array([[scores[s, arm, world, read][k] for k in metrics] for s in TEST])
            key = arm + "-" + read
            values[key] = x
            means.append(dict(world=world, policy=key, **dict(zip(metrics, x.mean(axis=0).tolist()))))
        for a, b in (("memory-true", "memory-zero"), ("memory-true", "memory-shuffled"),
                     ("memory-zero", "alarm-true"), ("memory-true", "alarm-true"),
                     ("memory-true", "constant-true")):
            delta = values[a] - values[b]
            lower, upper = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5], axis=0)
            for k, avg, lo, hi in zip(metrics, delta.mean(axis=0), lower, upper, strict=True):
                contrasts.append(dict(world=world, policy=a, baseline=b, metric=k,
                                      difference=float(avg), low=float(lo), high=float(hi)))
    save(folder / "means.csv", means)
    save(folder / "contrasts.csv", contrasts)
    return means, contrasts


def strategies(folder=OUTPUT):
    """Exploratory check on successful paths. Use only deterministic readouts."""
    _, policies = verified_policies(folder)
    table = stress.memory_table()
    draws = np.random.default_rng(10431).integers(len(TEST), size=(4000, len(TEST)))
    rows, comparisons = [], []
    names = ("alarm", "constant", "memory", "zero")
    for seed in TEST:
        memory = policies[seed, "memory"]
        group = [policies[seed, "alarm"], policies[seed, "constant"], memory,
                 np.tile(memory[:N], LEVELS)]
        counts, live = simulate(group, seed, memory=table)
        for i, arm in enumerate(names):
            paths = [path_scores(counts[:, i, j][:, live[i, j], :]) for j in range(len(STARTS))]
            rows.append(dict(seed=seed, arm=arm, simulated=float(live[i].mean()),
                             **{k: float(np.mean([r[k] for r in paths])) for k in paths[0]}))
    for k in ("diversity", "stable", "alternate", "distance", "food", "safety"):
        values = {a: np.array([r[k] for r in rows if r["arm"] == a]) for a in names}
        for a, b in (("memory", "zero"), ("memory", "alarm"), ("zero", "alarm"),
                     ("memory", "constant"), ("zero", "constant")):
            diff = values[a] - values[b]
            lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
            comparisons.append(dict(arm=a, baseline=b, metric=k, mean=float(values[a].mean()),
                                    control=float(values[b].mean()), difference=float(diff.mean()),
                                    low=float(lo), high=float(hi)))
    save(folder / "paths.csv", rows)
    save(folder / "path_contrasts.csv", comparisons)
    return comparisons

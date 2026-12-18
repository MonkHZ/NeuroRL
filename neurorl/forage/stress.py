"""Fitted Q experiment separating immediate threat, remembered adversity and urgency."""

import csv
from functools import lru_cache
from itertools import product

import numpy as np

from .evaluation import population
from .strategies import BOOTSTRAPS, FOLDER, path_scores, simulate
from .study import save
from .train import ITERATIONS, batch
from .world import ARMS, EXPOSURE, GAMMA, HORIZON, KILLED, N, STARTS, STARVED, STATES, WORLDS

SEEDS = range(9100, 9132)
VARIANTS = ("original", "alarm", "constant", "memory", "ungated")
LEVELS = 4
SIZE = N * LEVELS


def next_load(load, state, action, dest):
    """Only nonterminal outcomes update the trace. A decrease in health means a hit."""
    if dest.health < state.health:
        return min(3, load + 2)
    if state.near and dest.near:
        return min(3, load + 1)
    if not dest.near:
        return max(0, load - (2 if action == 2 else 1))
    return load


def extra_cost(state, action, load):
    room = min(1., (state.energy - 1)/2)
    alarm = state.near * (4-state.health)/3
    sustained = alarm + load/3
    return .12 * EXPOSURE[action] * np.array([
        0., room*alarm, room*(alarm+.5), room*sustained, sustained
    ])


@lru_cache(maxsize=1)
def penalties():
    return np.array([extra_cost(s, a, z) for z, s, a in product(range(LEVELS), STATES, range(4))])


@lru_cache(maxsize=3)
def edges(world):
    """Sparse nonterminal transitions indexed by (load, state, action)."""
    p = population(world)[0][:, :, :N].reshape(N*4, N)
    row, dest = np.nonzero(p)
    source = np.concatenate([z*N*4 + row for z in range(LEVELS)])
    target = np.array([next_load(z, STATES[r//4], r % 4, STATES[d])*N + d
                       for z in range(LEVELS) for r, d in zip(row, dest, strict=True)])
    return source, target, np.tile(p[row, dest], LEVELS)


def learn(seed, iterations=ITERATIONS):
    """Lift one shared empirical physical batch to all load states. Zero bootstrap on death."""
    transitions, rewards = batch(seed, (ARMS[-1],))
    source, target, _ = edges("standard")
    p = transitions[source % (N*4), target % N]
    pay = np.tile(rewards, (LEVELS, 1)) - penalties()
    v = np.zeros((SIZE, len(VARIANTS)))
    for _ in range(iterations):
        future = np.stack([np.bincount(source, p*v[target, k], minlength=SIZE*4)
                           for k in range(len(VARIANTS))], axis=1)
        q = (pay + GAMMA * future).reshape(SIZE, 4, -1)
        v = q.max(axis=1)
    return q.argmax(axis=1).T


def probes(policy):
    """Hold the physical state fixed, changing only the load presented to the policy."""
    low, high = policy[:N], policy[-N:]
    exposure = np.array(EXPOSURE)
    metrics = {}
    for label, mask in (("spare", [s.energy >= 3 and not s.near for s in STATES]),
                        ("urgent", [s.energy == 1 and not s.near for s in STATES])):
        a, b = low[mask], high[mask]
        metrics[f"switch_{label}"] = float((a != b).mean())
        metrics[f"exposure_{label}"] = float((exposure[b] - exposure[a]).mean())
    return metrics


def rollout(policy, world):
    """Exact 60-turn evaluation from zero load. Behavior rates use visits, not uniform probes."""
    source, target, prob = edges(world)
    used = policy[source//4] == source % 4
    src, dest, prob = source[used]//4, target[used], prob[used]
    x = np.zeros(SIZE)
    x[list(STARTS)] = 1/len(STARTS)
    visits = np.zeros(SIZE)
    for _ in range(HORIZON):
        visits += x
        x = np.bincount(dest, prob*x[src], minlength=SIZE)
    p = population(world)[0][np.arange(SIZE) % N, policy]
    death = visits @ p[:, [STARVED, KILLED]]
    if abs(x.sum() + death.sum() - 1) > 1e-9:
        raise ArithmeticError("Probability leak")
    near = np.tile([s.near == 1 for s in STATES], LEVELS)
    urgent = np.tile([s.energy == 1 for s in STATES], LEVELS)
    changed = policy != np.tile(policy[:N], LEVELS)
    return dict(changed_visits=float(visits[changed].sum()/visits.sum()),
                survival=float(x.sum()), starvation=float(death[0]), injuries=float(death[1]),
                defend=float(visits[near & (policy >= 2)].sum()/visits[near].sum()),
                seek=float(visits[urgent & (policy < 2)].sum()/visits[urgent].sum()),
                loaded=float(visits[N:].sum()/visits.sum()))


def train(folder=FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    frozen = []
    for seed in SEEDS:
        for arm, policy in zip(VARIANTS, learn(seed), strict=True):
            frozen.append(dict(seed=seed, arm=arm, decisions="".join(map(str, policy))))
    save(folder / "stress_policies.csv", frozen)


def read_frozen(folder=FOLDER):
    frozen = {}
    with (folder / "stress_policies.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            seed, arm = int(row["seed"]), row["arm"]
            policy = np.array([int(x) for x in row["decisions"]])
            if policy.shape != (SIZE,) or policy.max() > 3 or (seed, arm) in frozen:
                raise ValueError("Invalid stress policy")
            frozen[seed, arm] = policy
    if set(frozen) != set(product(SEEDS, VARIANTS)):
        raise ValueError("Missing or unexpected stress policies")
    return frozen


def evaluate(folder=FOLDER):
    scores = {}
    for (seed, arm), policy in read_frozen(folder).items():
        metrics = probes(policy)
        for world in WORLDS:
            scores[seed, arm, world] = dict(**metrics, **rollout(policy, world))
    save(folder / "stress_scores.csv", [
        dict(seed=s, arm=a, world=w, **v) for (s, a, w), v in scores.items()
    ])
    return scores


def summarize(scores, folder=FOLDER):
    draws = np.random.default_rng(9801).integers(len(SEEDS), size=(BOOTSTRAPS, len(SEEDS)))
    metrics = list(next(iter(scores.values())))
    means, rows = {}, []
    for world in WORLDS:
        values = {a: np.array([[scores[s, a, world][k] for k in metrics] for s in SEEDS])
                  for a in VARIANTS}
        for arm in VARIANTS:
            means[arm, world] = dict(zip(metrics, values[arm].mean(axis=0).tolist(), strict=True))
        for control in ("original", "alarm", "constant", "ungated"):
            diff = values["memory"] - values[control]
            limits = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5], axis=0)
            for j, metric in enumerate(metrics):
                rows.append(dict(world=world, control=control, metric=metric,
                                 difference=float(diff[:, j].mean()), low=float(limits[0, j]),
                                 high=float(limits[1, j])))
    save(folder / "stress_means.csv", [dict(arm=a, world=w, **m) for (a, w), m in means.items()])
    save(folder / "stress_contrasts.csv", rows)
    return means, rows


def memory_table():
    """Lookup for path simulation. Reuse the exact live-state edges and absorb all deaths."""
    source, target, _ = edges("standard")
    table = np.full((SIZE + 1, 4, N+2), SIZE, dtype=np.int16)
    table[source//4, source % 4, target % N] = target
    return table


def followup(folder=FOLDER):
    """Post hoc check using observed states, successful paths and a frozen memory readout."""
    policies = read_frozen(folder)
    lookup = memory_table()
    records = {}
    for seed in SEEDS:
        arms = {a: policies[seed, a] for a in VARIANTS}
        arms["clamped"] = np.tile(arms["memory"][:N], LEVELS)
        counts, live = simulate(list(arms.values()), seed, memory=lookup)
        for i, (arm, policy) in enumerate(arms.items()):
            outcomes = rollout(policy, "standard")
            per_start = [path_scores(counts[:, i, j][:, live[i, j], :]) for j in range(len(STARTS))]
            records[seed, arm] = dict(survival=outcomes["survival"],
                                      simulated=float(live[i].mean()),
                                      **{k: float(np.mean([r[k] for r in per_start])) for k in per_start[0]})
    save(folder / "stress_paths.csv", [
        dict(seed=s, arm=a, **metrics) for (s, a), metrics in records.items()])
    return records


def followup_contrasts(records, folder=FOLDER):
    rows = []
    draws = np.random.default_rng(9801).integers(len(SEEDS), size=(BOOTSTRAPS, len(SEEDS)))
    for arm in ("original", "alarm", "constant", "ungated", "clamped"):
        for k in records[SEEDS.start, "memory"]:
            a, b = [np.array([records[s, name][k] for s in SEEDS]) for name in ("memory", arm)]
            lo, hi = np.percentile((a-b)[draws].mean(axis=1), [2.5, 97.5])
            rows.append(dict(control=arm, metric=k, memory=float(a.mean()), baseline=float(b.mean()),
                             difference=float((a-b).mean()), low=float(lo), high=float(hi)))
    save(folder / "stress_path_contrasts.csv", rows)
    return rows

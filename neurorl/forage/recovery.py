"""Faster recovery and four separate emotion-inspired terms in the foraging task."""

from functools import lru_cache

import numpy as np

from . import stress, timing
from .analysis import read_grid
from .evaluation import population
from .meals import OUTPUT
from .strategies import TRIALS, path_scores, simulate
from .study import save
from .train import ITERATIONS, batch, fitted
from .world import ARMS, GAMMA, HORIZON, KILLED, N, STARTS, STARVED, STATES, WORLDS

SEEDS = range(12100, 12196)
EMOTIONS = ("relief", "frustration", "curiosity", "liking")
ARMS_TEST = ("memory", "fast", "retrained", "scarce", "zero", "alarm", "constant",
             "survival", *EMOTIONS)
FLAGS = {"frustration": 3, "curiosity": 2}
CONSTANT = .025
PHYSICAL = np.array(STATES, dtype=int)


def rule(arm):
    if arm not in ARMS_TEST:
        raise ValueError(arm)
    if arm in ("memory", "zero", "alarm", "constant", "survival"):
        return "normal"
    if arm in ("scarce", "frustration", "curiosity"):
        return arm
    return "fast"


def size(mode):
    return stress.SIZE * FLAGS.get(mode, 1)


@lru_cache(maxsize=15)
def graph(mode, world="standard"):
    """Lift the usual stress edges, retaining all physical transition probabilities."""
    src, dst, prob = stress.edges(world)
    if mode == "normal":
        return src, dst, prob
    if mode not in ("fast", "scarce", "frustration", "curiosity"):
        raise ValueError(mode)
    a = src % 4
    now = PHYSICAL[src//4 % N]
    after = PHYSICAL[dst % N]
    safe = (after[:, 4] == 0) & (after[:, 2] >= now[:, 2])
    if mode == "scarce":
        safe &= after[:, 3] == 0
    dest = np.where(safe, dst % N, dst)
    if mode == "frustration":
        # A nonterminal failed meal loses exactly one unit of energy.
        failed = (a < 2) & (after[:, 1] == now[:, 1] - 1)
        dest = dest + stress.SIZE*np.where(failed, a+1, 0)
        dest = np.tile(dest, 3)
    elif mode == "curiosity":
        # Even a risky crossing exhausts the single chance at a novelty bonus.
        dest = np.concatenate([dest + stress.SIZE*(a == 3), dest + stress.SIZE])
    else:
        return src, dest, prob
    src = np.concatenate([src + flag*stress.SIZE*4 for flag in range(FLAGS[mode])])
    return src, dest, np.tile(prob, FLAGS[mode])


@lru_cache(maxsize=4)
def bonus(arm):
    """Immediate increments on live edges, plus a possible cost on attempted actions."""
    mode = rule(arm)
    src, dst, _ = graph(mode)
    now = PHYSICAL[src//4 % N]
    after = PHYSICAL[dst % N]
    cost = np.zeros(size(mode)*4)
    unhurt = after[:, 2] >= now[:, 2]
    if arm == "relief":
        gain = .06*((now[:, 4] == 1) & (after[:, 4] == 0) & unhurt)
    elif arm == "liking":
        kept = after[:, 1] - now[:, 1] + 1
        gain = .04*(6-now[:, 1])/5 * np.minimum(kept, 2)/2
    elif arm == "curiosity":
        room = np.minimum(1., (now[:, 1]-1)/2)
        gain = .08*room*((src//4 < stress.SIZE) & (src % 4 == 3) & (now[:, 4] == 0) & unhurt)
    elif arm == "frustration":
        gain = np.zeros(len(src))
        rows = np.arange(size(mode)*4)
        cost = .045*(rows//(4*stress.SIZE) == rows % 4 + 1)
    else:
        raise ValueError(arm)
    return gain, cost


def learn(arm, transition, pay):
    """Fitted Q on the same sampled outcomes for every rule."""
    mode = rule(arm)
    src, dst, _ = graph(mode)
    n = size(mode)
    prob = transition[src % (4*N), dst % N]
    base = np.tile(pay, n//N) - np.tile(stress.penalties()[:, 3], n//stress.SIZE)
    if arm in EMOTIONS:
        gain, cost = bonus(arm)
        base += np.bincount(src, prob*gain, minlength=n*4) - cost
    value = np.zeros(n)
    for _ in range(ITERATIONS):
        y = base + GAMMA * np.bincount(src, prob*value[dst], minlength=n*4)
        q = y.reshape(n, 4)
        value = q.max(axis=1)
    return q.argmax(axis=1)


def policies(seed):
    p, rewards = batch(seed, (ARMS[-1], ARMS[0]))
    normal = learn("memory", p, rewards[:, 0])
    # A deterministic policy is fully described by its greedy actions.
    result = {"memory": normal, "fast": normal, "scarce": normal,
              "zero": np.tile(normal[:N], stress.LEVELS)}
    fixed = np.column_stack([rewards[:, 0] - timing.ALARM,
                             rewards[:, 0] - timing.ALARM - CONSTANT*timing.UNIT, rewards[:, 1]])
    for name, policy in zip(("alarm", "constant", "survival"), fitted((p, fixed)), strict=True):
        result[name] = np.tile(policy, stress.LEVELS)
    for arm in ("retrained", *EMOTIONS):
        result[arm] = learn(arm, p, rewards[:, 0])
    return result


def train(folder=OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        p = policies(seed)
        rows.extend(dict(seed=seed, arm=a, decisions="".join(map(str, p[a]))) for a in ARMS_TEST)
        if (seed-SEEDS.start+1) % 24 == 0:
            print(f"Saved decisions for {len(rows)} seed and arm combinations.", flush=True)
    save(folder / "policies.csv", rows)


def load(folder=OUTPUT):
    records = read_grid(folder/"policies.csv", ("seed", "arm"), (SEEDS, ARMS_TEST))
    group = {}
    for (seed, arm), row in records.items():
        p = np.array(list(row["decisions"]), dtype=int)
        if p.shape != (size(rule(arm)),) or p.min() < 0 or p.max() > 3:
            raise ValueError(f"Invalid policy {seed} {arm}")
        group[seed, arm] = p
    for seed in SEEDS:
        frozen = group[seed, "memory"]
        if any(not np.array_equal(frozen, group[seed, a]) for a in ("fast", "scarce")):
            raise ValueError("Recovery-only interventions must freeze the policy")
        if not np.array_equal(np.tile(frozen[:N], stress.LEVELS), group[seed, "zero"]):
            raise ValueError("Invalid zero readout")
    return group


@lru_cache(maxsize=5)
def table(mode):
    src, dst, _ = graph(mode)
    n = size(mode)
    lookup = np.full((n+1, 4, N+2), n, dtype=np.int16)
    lookup[src//4, src % 4, dst % N] = dst
    return lookup


def diversity(frozen, folder=OUTPUT, *, seeds=SEEDS, arms_test=ARMS_TEST, mode_for=rule):
    """Matched environment draws for all arms. Only completed paths count."""
    rows = []
    for seed in seeds:
        for mode in dict.fromkeys(map(mode_for, arms_test)):
            arms = [arm for arm in arms_test if mode_for(arm) == mode]
            counts, alive = simulate([frozen[seed, arm] for arm in arms], seed, memory=table(mode))
            for i, a in enumerate(arms):
                part = [path_scores(counts[:, i, j][:, alive[i, j], :]) for j in range(len(STARTS))]
                scores = {k: float(np.mean([r[k] for r in part])) for k in part[0]}
                rows.append(dict(seed=seed, arm=a, simulated=float(alive[i].mean()), **scores))
        if (seed-seeds.start+1) % 24 == 0:
            print(f"Scored {len(rows)*len(STARTS)*TRIALS:,} test paths.", flush=True)
    save(folder/"paths.csv", rows)


def evaluate(policy, mode, world, baseline=None):
    """Exact survival, skipped actions and behavior rates for a frozen controller."""
    n = size(mode)
    src, dst, w = graph(mode, world)
    keep = policy[src//4] == src % 4
    i, j, p = src[keep]//4, dst[keep], w[keep]
    rows = np.arange(n)
    calm = policy[rows - (rows//N % stress.LEVELS)*N]
    skip = (policy >= 2) & (calm < 2)
    state = PHYSICAL[rows % N]
    mass = np.zeros(n)
    mass[list(STARTS)] = 1/len(STARTS)
    before_skip, before_move = mass.copy(), mass.copy()
    ever = moved = 0.
    visits = np.zeros(n)
    for t in range(HORIZON):
        if t == HORIZON-1:
            prior = visits.copy()
        visits += mass
        ever += before_skip[skip].sum()
        before_skip[skip] = 0.
        before_skip = np.bincount(j, p*before_skip[i], minlength=n)
        if t < 10:
            moved += before_move[policy == 3].sum()
            before_move[policy == 3] = 0.
            before_move = np.bincount(j, p*before_move[i], minlength=n)
        mass = np.bincount(j, p*mass[i], minlength=n)
    transitions, gains = population(world)
    deaths = visits @ transitions[rows % N, policy][:, [STARVED, KILLED]]
    if abs(mass.sum() + deaths.sum() - 1) > 1e-9:
        raise ArithmeticError("Lost probability")
    near = state[:, 4] == 1
    failed = (policy[i] < 2) & (state[j, 1] == state[i, 1] - 1)
    opportunities = prior[i]*p*failed
    repeat = opportunities[policy[j] == policy[i]].sum()/opportunities.sum()
    hungry = state[:, 1] <= 2
    extra = {}
    if baseline is not None:
        changed = policy != baseline
        extra = dict(changed=float(visits[changed].sum()/visits.sum()),
                     restored=float(visits[(baseline >= 2) & (policy < 2)].sum()),
                     deferred=float(visits[(baseline < 2) & (policy >= 2)].sum()))
    return dict(**extra, survival=float(mass.sum()), starvation=float(deaths[0]), injuries=float(deaths[1]),
                skip=float(ever), attempts=float(visits[policy < 2].sum()),
                retained_food=float(visits @ gains[rows % N, policy, 0]), near_turns=float(visits[near].sum()),
                defend=float(visits[near & (policy >= 2)].sum()/visits[near].sum()),
                repeat=float(repeat), moved10=float(moved),
                hungry_gather=float(visits[hungry & (policy == 0)].sum()/visits[hungry].sum()))


def evaluate_all(frozen, folder=OUTPUT):
    scores = []
    for (seed, arm), policy in frozen.items():
        for world in WORLDS:
            scores.append(dict(seed=seed, arm=arm, world=world, **evaluate(policy, rule(arm), world)))
    save(folder/"scores.csv", scores)


def bootstrap(x, draws):
    x = np.asarray(x)
    low, high = np.percentile(x[draws].mean(axis=1), [2.5, 97.5], axis=0)
    return x.mean(axis=0), low, high


def controls(arm):
    names = ["memory"] if arm != "memory" else []
    if arm in EMOTIONS:
        names.append("retrained")
    if arm == "fast":
        names.extend(["zero", "retrained", "alarm", "constant", "survival"])
    return names


def summarize(folder=OUTPUT, *, seeds=SEEDS, arms_test=ARMS_TEST, comparisons=controls):
    draws = np.random.default_rng(12409).integers(len(seeds), size=(4000, len(seeds)))
    paths = read_grid(folder/"paths.csv", ("seed", "arm"), (seeds, arms_test))
    exact = read_grid(folder/"scores.csv", ("seed", "arm", "world"), (seeds, arms_test, WORLDS))
    means, contrasts = [], []
    for world in WORLDS:
        values = {}
        metrics = list(next(iter(exact.values())))
        if world == "standard":
            path_keys = list(next(iter(paths.values())))
            if set(metrics).intersection(path_keys):
                raise ValueError("Overlapping evaluation metrics")
            metrics += path_keys
        for arm in arms_test:
            rows = []
            for seed in seeds:
                v = exact[seed, arm, world].copy()
                if world == "standard":
                    v.update(paths[seed, arm])
                rows.append([float(v[k]) for k in metrics])
            x = values[arm] = np.array(rows)
            if not np.isfinite(x).all():
                raise ValueError(f"Invalid results for {arm}")
            means.append(dict(arm=arm, world=world, **dict(zip(metrics, x.mean(axis=0).tolist()))))
        for arm in arms_test:
            for control in comparisons(arm):
                diff, lo, hi = bootstrap(values[arm] - values[control], draws)
                for j, metric in enumerate(metrics):
                    contrasts.append(dict(world=world, arm=arm, control=control, metric=metric,
                                          difference=float(diff[j]), low=float(lo[j]), high=float(hi[j])))
    save(folder/"means.csv", means)
    save(folder/"contrasts.csv", contrasts)
    return means, contrasts


def passes(contrasts):
    thresholds = {"survival": 0., "diversity": -.01, "stable": -.005}
    lower = {r["metric"]: r["low"] for r in contrasts if r["arm"] == "fast"
             and r["control"] == "memory" and r["world"] == "standard"}
    return all(lower[k] > cut for k, cut in thresholds.items())

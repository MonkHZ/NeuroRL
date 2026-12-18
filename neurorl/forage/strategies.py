"""Within-policy diversity among successful paths, conditional on initial state."""

import csv
from functools import lru_cache
from itertools import product

import numpy as np

from .. import RESULTS
from .evaluation import rollout
from .study import save
from .train import online
from .world import ARMS, GRID, HORIZON, N, STARTS, law

FOLDER = RESULTS / "strategies"
SEEDS = range(8100, 8260)
REWARDS = {"adaptive": ARMS[-1], "tuned": GRID[1], "balanced": ARMS[2], "survival": ARMS[0]}
TRIALS = 512
BOOTSTRAPS = 2000


def train(folder=FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in SEEDS:
        for name, reward in REWARDS.items():
            policy = online("Q-learning", seed, reward)
            records.append(dict(seed=seed, arm=name, decisions="".join(map(str, policy)),
                                survival=rollout(policy)["survival"]))
        if (seed + 1) % 20 == 0:
            print(f"Trained {len(records)} Q-learning policies.", flush=True)
    save(folder / "policies.csv", records)


@lru_cache(maxsize=1)
def sampler():
    """Flatten transition CDFs into consecutive unit intervals, including absorbing states."""
    cuts, destinations = [], []
    for i, state in enumerate(law()):
        for action, outcomes in enumerate(state):
            boundary = i*4 + action
            for o in outcomes:
                boundary += o.probability
                cuts.append(boundary)
                destinations.append(o.dest)
            cuts[-1] = i*4 + action + 1
    for dead in (N, N+1):
        for a in range(4):
            cuts.append(dead*4 + a + 1)
            destinations.append(dead)
    return np.array(cuts), np.array(destinations)


def simulate(policies, seed, trials=TRIALS, memory=None):
    """Return two half-episode action counts and the survival mask. Axes are arm, start, path."""
    cuts, dest = sampler()
    policies = np.pad(np.asarray(policies, dtype=int), ((0, 0), (0, 2)))
    which = np.arange(len(policies))[:, None, None]
    shape = (len(policies), len(STARTS), trials)
    state = np.broadcast_to(np.array(STARTS)[None, :, None], shape)
    actions = np.empty((HORIZON, *shape), dtype=np.int8)
    rng = np.random.default_rng(seed + 500_000)
    index = state
    for t in range(HORIZON):
        a = policies[which, index]
        actions[t] = a
        u = rng.random(shape[1:])
        state = dest[np.searchsorted(cuts, state*4 + a + u, side="right")]
        # Memory maps a prior augmented state, action and physical destination
        # to a new augmented state. Absorbing paths are discarded at the end.
        index = state if memory is None else memory[index, a, state]
    blocks = actions.reshape(2, HORIZON//2, *shape)
    counts = np.stack([(blocks == a).sum(axis=1, dtype=np.int16) for a in range(4)], axis=-1)
    return counts, state < N


def categories(counts, alternative=False):
    """Integer cross-products keep the category boundaries exact."""
    gather, hunt, shelter, move = np.asarray(counts, dtype=int).T
    feeding, defense = gather + hunt, shelter + move
    lo, hi, denominator = (5, 30, 4) if alternative else (10, 40, 3)
    food = np.select([feeding == 0, 100*hunt < lo*feeding, 100*hunt < hi*feeding],
                     [3, 0, 1], default=2)
    safety = np.select([defense == 0, denominator*shelter < defense,
                        denominator*move < defense], [3, 0, 2], default=1)
    return 4*food + safety


def disagreement(labels, total=None):
    """Probability of distinct categories without replacement among all pairs."""
    n = len(labels) if total is None else total
    if n < 2:
        raise ValueError("Insufficient surviving paths")
    freq = np.bincount(labels)
    return (len(labels)**2 - freq @ freq) / (n*(n-1))


def path_scores(halves):
    """Score a single policy and start after filtering to 60-turn successes."""
    first, second = halves
    full = first + second
    n = len(full)
    label = categories(full)
    early, late = categories(first), categories(second)
    persistent = early == late
    shares = full / HORIZON
    return dict(diversity=disagreement(label), food=disagreement(label//4),
                safety=disagreement(label % 4), alternate=disagreement(categories(full, True)),
                distance=2*shares.var(axis=0, ddof=1).sum(),
                stable=disagreement(early[persistent], n), retained=float(persistent.mean()))


def load_policies(folder=FOLDER):
    records = {}
    with (folder / "policies.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = int(row["seed"]), row["arm"]
            p = np.array([int(x) for x in row["decisions"]])
            if key in records or p.shape != (N,) or p.max() > 3:
                raise ValueError(f"Invalid policy at {key}")
            survival = rollout(p)["survival"]
            if abs(survival - float(row["survival"])) > 1e-9:
                raise ValueError(f"Survival mismatch {key}")
            records[key] = (p, survival)
    if set(records) != set(product(SEEDS, REWARDS)):
        raise ValueError("Incomplete policy grid")
    return records


def score(folder=FOLDER):
    policies = load_policies(folder)
    rows = []
    for seed in SEEDS:
        counts, live = simulate([policies[seed, name][0] for name in REWARDS], seed)
        for i, arm in enumerate(REWARDS):
            for j, start in enumerate(STARTS):
                mask = live[i, j]
                if mask.sum() < 2:
                    raise ValueError(f"Too few successes for {seed}, {arm}, {start}")
                metrics = path_scores(counts[:, i, j][:, mask, :])
                rows.append(dict(seed=seed, arm=arm, start=start, survivors=int(mask.sum()), **metrics))
        if (seed+1-SEEDS.start) % 40 == 0:
            print(f"Evaluated {len(rows)*TRIALS:,} test paths.", flush=True)
    save(folder / "paths.csv", rows)


METRICS = ("survival", "diversity", "food", "safety", "alternate", "distance", "stable", "retained")


def matching(x, y, width):
    """Give each shared survival band mass equal to its smaller count."""
    if len(x) != len(y) or width <= 0:
        raise ValueError("Invalid matching inputs")
    groups = [np.where(v >= .80, np.floor((v-.80)/width + 1e-10), -1).astype(int)+1
              for v in (x, y)]
    size = 2 + int(.20/width)
    counts = np.array([np.bincount(g, minlength=size) for g in groups])
    mass = counts.min(axis=0)
    mass[0] = 0
    if not mass.sum():
        raise ValueError("No support at comparable survival")
    weights = np.array([mass[g] / c[g] for g, c in zip(groups, counts, strict=True)])
    return int(mass.sum()), weights / mass.sum()


def compare(data, width, draws):
    """Re-match every paired bootstrap sample, including duplicate draws."""
    def estimate(values):
        overlap, weights = matching(*values[:, :, 0], width)
        return overlap, (weights > 0).sum(axis=1), (weights[:, :, None]*values).sum(axis=1)

    overlap, support, means = estimate(data)
    reps = np.empty((len(draws), len(METRICS)))
    for i, idx in enumerate(draws):
        a, b = estimate(data[:, idx])[2]
        reps[i] = a - b
    limits = np.percentile(reps, [2.5, 97.5], axis=0)
    return overlap, support, means, limits


def summarize(folder=FOLDER):
    from .analysis import read_grid
    policies = load_policies(folder)
    paths = read_grid(folder / "paths.csv", ("seed", "arm", "start"),
                      (SEEDS, REWARDS, tuple(map(str, STARTS))))
    scores, full = {}, []
    for arm in REWARDS:
        rows = []
        for seed in SEEDS:
            events = [paths[seed, arm, str(start)] for start in STARTS]
            if not all(2 <= int(r["survivors"]) <= TRIALS for r in events):
                raise ValueError("Invalid success counts")
            values = [np.mean([float(r[k]) for r in events]) for k in METRICS[1:]]
            rows.append([policies[seed, arm][1], *values])
        scores[arm] = np.array(rows)
        if not np.isfinite(scores[arm]).all():
            raise ValueError("Non-finite scores")
        full.append(dict(arm=arm, above_floor=int((scores[arm][:, 0] >= .80).sum()),
                         **dict(zip(METRICS, scores[arm].mean(axis=0), strict=True))))
    rng = np.random.default_rng(9801)
    draws = rng.integers(len(SEEDS), size=(BOOTSTRAPS, len(SEEDS)))
    rows = []
    for arm in ("tuned", "balanced", "survival"):
        for width in (.005, .0025, .01):
            data = np.stack([scores["adaptive"], scores[arm]])
            overlap, support, means, limits = compare(data, width, draws)
            for j, metric in enumerate(METRICS):
                a, b = means[:, j]
                lo, hi = limits[:, j]
                rows.append(dict(control=arm, width_pp=width*100, overlap=overlap,
                                 adaptive_n=int(support[0]), control_n=int(support[1]),
                                 metric=metric, adaptive=float(a), baseline=float(b),
                                 difference=float(a-b), low=float(lo), high=float(hi)))
    save(folder / "unmatched.csv", full)
    save(folder / "matched.csv", rows)
    return full, rows

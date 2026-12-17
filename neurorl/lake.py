"""Controlled comparison of training rewards on the standard slippery 4x4 lake."""

from collections import defaultdict
import csv
from functools import lru_cache
from math import isfinite, sqrt
from random import Random
from statistics import fmean, stdev

from .chemistry import Appraisal, targets

MAP = ("SFFF", "FHFH", "FFFH", "HFFG")
TILES = "".join(MAP)
STATES = tuple(s for s, tile in enumerate(TILES) if tile not in "HG")
ARMS = ("native", "progress", "fixed", "adaptive")
SEEDS = range(731, 751)
FOLLOWUP_SEEDS = range(7310, 7330)
FOLLOWUP_ARMS = ("native", "pain", "progress_pain", "fixed", "adaptive")
CHECKPOINTS = (2000, 10000, 20000)
GAMMA = .97
LR = .10
HORIZON = 100


def dynamics(success_rate):
    """Use the actual Gymnasium transition law for both sampling and evaluation."""
    import gymnasium as gym
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, success_rate=success_rate)
    try:
        if env.unwrapped.desc.tobytes().decode() != TILES or env.spec.max_episode_steps != HORIZON:
            raise ValueError("Unexpected map or episode length")
        return {s: tuple(tuple((float(p), int(dest)) for p, dest, _, _ in env.unwrapped.P[s][a])
                         for a in range(4)) for s in STATES}
    finally:
        env.close()


def neighbors(s):
    r, c = divmod(s, 4)
    return [4*i+j for i, j in ((r,c-1), (r+1,c), (r,c+1), (r-1,c)) if 0 <= i < 4 and 0 <= j < 4]


def event(s):
    danger = 3 if TILES[s] == "H" else 0 if TILES[s] == "G" else sum(
        TILES[p] == "H" for p in neighbors(s))
    return Appraisal(0, danger, 3-danger, 0, 0, 0, 0, 0, 0)


def distance(s):
    return 0 if TILES[s] in "HG" else (6 - s//4 - s%4) / 6


@lru_cache(maxsize=None)
def reward(arm, s, dest):
    native = float(TILES[dest] == "G")
    if arm == "native":
        return native
    penalty = .20 * (TILES[dest] == "H")
    if arm == "pain":
        return native - penalty
    value = native + .15 * (distance(s) - GAMMA * distance(dest))
    if arm == "progress":
        return value
    if arm == "progress_pain":
        return value - penalty
    if arm not in {"fixed", "adaptive"}:
        raise ValueError(arm)
    risk = .7 if arm == "fixed" else .5 + targets(event(s)).stress
    return value - penalty - .01 * risk * event(dest).unhandled


def greedy(values):
    best = max(values)
    return tuple(i for i, v in enumerate(values) if v == best)


def choose(q, state, epsilon, rng):
    # Use two random variates per action choice, including ties.
    explore = rng.random() < epsilon
    options = range(4) if explore else greedy(q[state])
    return options[int(rng.random()*len(options))]


def train(table, algorithm, arm, seed, kernel=None, checkpoints=CHECKPOINTS):
    """Semi-gradient TD. A Gram matrix is equivalent to a linear head on frozen features."""
    if algorithm not in ("q", "sarsa"):
        raise ValueError(algorithm)
    rng, slips = Random(seed), Random(seed + 100000)
    q = [[0.] * 4 for _ in TILES]
    s = age = 0
    a = choose(q, s, .30, rng)
    total = max(checkpoints)
    for t in range(1, total+1):
        outcomes = table[s][a]
        x = slips.random()
        dest = outcomes[0][1] if x < outcomes[0][0] else (
            outcomes[1][1] if x < outcomes[0][0]+outcomes[1][0] else outcomes[2][1])
        terminal = TILES[dest] in "GH"
        age += 1
        reset = terminal or age == HORIZON
        epsilon = .30 - .25 * t/total
        # At truncation SARSA needs a counterfactual continuation action.
        if not terminal:
            next_action = choose(q, dest, epsilon, rng)
            future = max(q[dest]) if algorithm == "q" else q[dest][next_action]
        else:
            future = 0.
        delta = LR * (reward(arm, s, dest) + GAMMA * future - q[s][a])
        if not isfinite(delta):
            raise ArithmeticError(f"Non-finite TD update at {t}")
        if kernel is None:
            q[s][a] += delta
        else:
            for i, similarity in zip(STATES, kernel[s], strict=True):
                q[i][a] += delta * similarity
        if reset:
            s = age = 0
            a = choose(q, 0, epsilon, rng)
        else:
            s, a = dest, next_action
        if t in checkpoints:
            yield t, {i: greedy(q[i]) for i in STATES}


def evaluate(table, policy, horizon=HORIZON):
    """Exact finite-horizon absorption probabilities, independent of training reward."""
    edges = {}
    for s, actions in policy.items():
        row = defaultdict(float)
        for a in actions:
            for prob, dest in table[s][a]:
                row[dest] += prob/len(actions)
        edges[s] = tuple(row.items())
    alive = [0.]*16
    alive[0] = 1.
    goal = hole = 0.
    for _ in range(horizon):
        new = [0.]*16
        for s, row in edges.items():
            for dest, p in row:
                new[dest] += alive[s]*p
        goal += new[15]
        hole += new[5]+new[7]+new[11]+new[12]
        alive = new
    timeout = sum(alive[s] for s in STATES)
    if abs(goal + hole + timeout - 1) > 1e-9:
        raise ArithmeticError("Probability mass was lost")
    return dict(goal=goal, hole=hole, timeout=timeout)


def run_benchmark(output, representations=None, *, followup=False):
    training, transfer = dynamics(1/3), dynamics(.5)
    seeds, arms = (FOLLOWUP_SEEDS, FOLLOWUP_ARMS) if followup else (SEEDS, ARMS)
    if followup:
        output = output / "followup"
    output.mkdir(exist_ok=True, parents=True)
    variants = [("tabular", "q", None), ("tabular", "sarsa", None)]
    if representations is not None:
        variants = [(name, "q", kernel) for name, kernel in representations.items()]
    for name, algo, kernel in variants:
        records, policies = [], []
        for seed in seeds:
            for arm in arms:
                for steps, policy in train(training, algo, arm, seed, kernel):
                    policies.append(dict(seed=seed, arm=arm, steps=steps,
                                         **{f"s{s}": "".join("LDRU"[a] for a in policy[s]) for s in STATES}))
                    for condition, law in (("standard", training), ("transfer", transfer)):
                        records.append(dict(features=name, algorithm=algo, seed=seed, arm=arm,
                                            steps=steps, condition=condition, **evaluate(law, policy)))
        path = output / f"{name}-{algo}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        with (output / f"{name}-{algo}-policies.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(policies[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(policies)
        print(f"{name} {algo} — {len(records)} evaluations", flush=True)


def paired_delta(values, reference):
    """Percentage point difference and two-sided 95% t interval, df = 19."""
    if set(values) not in (set(SEEDS), set(FOLLOWUP_SEEDS)) or set(reference) != set(values):
        raise ValueError("Expected exactly twenty paired seeds")
    diff = [100 * (values[s]-reference[s]) for s in sorted(values)]
    mean = fmean(diff)
    half_width = 2.0930240544 * stdev(diff) / sqrt(len(SEEDS))
    return mean, mean-half_width, mean+half_width

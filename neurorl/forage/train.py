"""Compare matched rewards with online TD and a fixed-data fitted Q control."""

from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate
from random import Random

import numpy as np

from .world import GAMMA, HORIZON, N, STATES, law

STEPS = 120_000
SAMPLES = 192
ITERATIONS = 100
ONLINE = ("Q-learning", "SARSA")


@lru_cache(maxsize=24)
def simulator(reward):
    result = []
    for s, actions in zip(STATES, law()):
        state = []
        for a, outcomes in enumerate(actions):
            cuts = tuple(accumulate(o.probability for o in outcomes))[:-1]
            choices = tuple((o.dest, reward.value(s, a, o)) for o in outcomes)
            state.append((cuts, choices))
        result.append(state)
    return result


def online(learner, seed, reward, steps=STEPS):
    """Only the selected action yields a sample. No evaluator is available during training."""
    if learner not in ONLINE:
        raise ValueError(learner)
    sim = simulator(reward)
    noise = Random(seed + 100_000).random
    start = Random(seed + 200_000).randrange
    explore = Random(seed).random
    continuation = Random(seed + 300_000).random
    q = [[0.] * 4 for _ in STATES]
    sarsa = learner == "SARSA"
    s, age = start(N), 0
    a = int(4*explore()) if explore() < .35 else 0
    for t in range(1, steps+1):
        cuts, options = sim[s][a]
        dest, pay = options[bisect_right(cuts, noise())]
        age += 1
        terminal = dest >= N
        restart = terminal or age == HORIZON
        upcoming = start(N) if restart else dest
        eps = .35 - .32 * t / steps
        values = q[upcoming]
        choice = int(4 * explore())
        next_a = choice if explore() < eps else values.index(max(values))
        if not terminal:
            if not sarsa:
                future = max(q[dest])
            elif not restart:
                future = q[dest][next_a]
            else:
                # Counterfactual next action if this rollout had continued past its time limit.
                future = (q[dest][int(4*continuation())] if continuation() < eps else max(q[dest]))
            pay += GAMMA * future
        q[s][a] += .1 * (pay - q[s][a])
        s, a = upcoming, next_a
        if restart:
            age = 0
    return np.argmax(q, axis=1)


def projection(kernel):
    """Hat matrix for ridge regression on centered unit vectors plus a bias."""
    k = kernel + 1.
    return np.linalg.solve(k + .05*np.eye(N), k)


@lru_cache(maxsize=8)
def design(rewards):
    probabilities, dest, returns, rows = [], [], [], []
    for i, actions in enumerate(law()):
        for a, outcomes in enumerate(actions):
            for o in outcomes:
                rows.append(i * 4 + a)
                probabilities.append(o.probability)
                dest.append(o.dest)
                returns.append([arm.value(STATES[i], a, o) for arm in rewards])
    rows = np.asarray(rows)
    groups = np.flatnonzero(np.r_[True, np.diff(rows) != 0])
    return rows, np.asarray(probabilities), np.asarray(dest), np.asarray(returns), groups


def batch(seed, rewards, samples=SAMPLES):
    """Empirical law for uniform coverage. All reward arms reuse the same transitions."""
    rows, probabilities, dest, pay, groups = design(rewards)
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(rows))
    for i, end in zip(groups, np.r_[groups[1:], len(rows)], strict=True):
        counts[i:end] = rng.multinomial(samples, probabilities[i:end]) / samples
    p = np.zeros((N*4, N+2))
    np.add.at(p, (rows, dest), counts)
    immediate = np.add.reduceat(pay * counts[:, None], groups, axis=0)
    return np.ascontiguousarray(p[:, :N]), immediate


def fitted(data, projector=None, iterations=ITERATIONS):
    """Fit one action head per arm to successive discounted value targets."""
    p, pay = data
    v = np.zeros((N, pay.shape[1]))
    for _ in range(iterations):
        y = pay + GAMMA * (p @ v)
        if projector is not None:
            y = (projector @ y.reshape(N, -1)).reshape(N*4, -1)
        q = y.reshape(N, 4, -1)
        v = q.max(axis=1)
    if not np.isfinite(q).all():
        raise ArithmeticError("Fitted Q diverged")
    return q.argmax(axis=1).T

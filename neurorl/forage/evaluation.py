"""Reward-independent, exact evaluation of a frozen policy."""

from functools import lru_cache
from math import exp

import numpy as np

from .world import ACTIONS, HORIZON, INDEX, KILLED, N, STARTS, STARVED, STATES, law

FACTORS = {"hunger": ("energy", 1, 5), "health": ("health", 1, 3), "danger": ("near", 1, 0)}


def make_probes():
    probes = {}
    for name, (attr, lo, hi) in FACTORS.items():
        pairs = [(i, INDEX[s._replace(**{attr: hi})]) for i, s in enumerate(STATES)
                 if getattr(s, attr) == lo]
        probes[name] = np.asarray(pairs).T
    return probes


PROBES = make_probes()


@lru_cache(maxsize=None)
def population(world):
    p = np.zeros((N, 4, N+2))
    gains = np.zeros((N, 4, 2))
    for i, state in enumerate(law(world)):
        for a, outcomes in enumerate(state):
            for o in outcomes:
                p[i, a, o.dest] += o.probability
                gains[i, a, 0] += o.probability * o.food
                gains[i, a, 1] += o.probability * o.hit
    return p, gains


@lru_cache(maxsize=None)
def reference(world, horizon=30):
    """P(survive | first action, then finite-horizon optimal continuation)."""
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    alive = population(world)[0][:, :, :N]
    v = np.ones(N)
    for _ in range(horizon):
        scores = alive @ v
        v = scores.max(axis=1)
    return scores


def switches(policy, world):
    scores = reference(world)
    loss = scores.max(axis=1) - scores[np.arange(N), policy]
    out = {}
    for name, (a, b) in PROBES.items():
        changed = policy[a] != policy[b]
        out["switch_" + name] = float(changed.mean())
        for tolerance in (1, 2, 5):
            viable = np.maximum(loss[a], loss[b]) <= tolerance/100 + 1e-12
            out[f"viable{tolerance}_{name}"] = float((changed & viable).mean())
    for key in ("switch", "viable1", "viable2", "viable5"):
        out[key] = sum(out[key + "_" + name] for name in PROBES) / len(PROBES)
    return out


def effective_actions(shares):
    """One for a single repeated action, four for an even mix."""
    positive = shares[shares > 0]
    return exp(float(-positive @ np.log(positive)))


def rollout(policy, world="standard", horizon=HORIZON):
    """Accumulate live state occupancy and all absorbing mass over the horizon."""
    p, gains = population(world)
    rows = np.arange(N)
    selected = p[rows, policy]
    alive = np.ascontiguousarray(selected[:, :N])
    mass = np.zeros(N)
    mass[list(STARTS)] = 1/len(STARTS)
    visits = np.zeros(N)
    for _ in range(horizon):
        visits += mass
        mass = mass @ alive
    survival = float(mass.sum())
    starvation = float(visits @ selected[:, STARVED])
    deaths = float(visits @ selected[:, KILLED])
    if abs(survival + starvation + deaths - 1) > 1e-9:
        raise ArithmeticError("Episode probability leaked")
    turns = float(visits.sum())
    shares = np.bincount(policy, weights=visits, minlength=4) / turns
    food, hits = visits @ gains[rows, policy]
    return dict(survival=survival, starvation=starvation, injuries=deaths,
                turns=turns, food=float(food), hits=float(hits),
                effective=effective_actions(shares), **dict(zip(ACTIONS, shares.tolist())))


def evaluate(policy, world):
    policy = np.asarray(policy)
    if (policy.shape != (N,) or policy.dtype.kind not in "iu"
            or (policy < 0).any() or (policy >= len(ACTIONS)).any()):
        raise ValueError("Expected one legal integer action per live state")
    return {**switches(policy, world), **rollout(policy, world)}


def survivor_actions(policy, horizon=HORIZON):
    """Effective action count in paths that survive to the horizon, standard world."""
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    alive = np.ascontiguousarray(population("standard")[0][np.arange(N), policy, :N])
    visits = np.zeros((horizon, N))
    visits[0, list(STARTS)] = 1/len(STARTS)
    for t in range(1, horizon):
        visits[t] = visits[t-1] @ alive
    survival = np.ones(N)
    conditional = np.zeros(N)
    for row in visits[::-1]:
        survival = alive @ survival
        conditional += row * survival
    if conditional.sum() == 0:
        return None
    shares = np.bincount(policy, weights=conditional, minlength=4) / conditional.sum()
    return effective_actions(shares)

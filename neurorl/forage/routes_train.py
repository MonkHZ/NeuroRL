"""Fitted foragers with separately switchable route evidence at two learning stages."""

import csv
import json
import platform
from datetime import datetime, timezone
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from .world import ARMS, EXPOSURE, GAMMA, GRID, INDEX, KILLED, N, STARVED, STATES, Outcome, State
from .stress import SIZE, extra_cost, next_load

SEEDS = range(15200, 15296)
VALIDATION = range(15100, 15108)
SAMPLES = 64
UPDATES = 100
BUNDLE = "neurorl_routes_15200"
CHOICES = ("gather", "hunt", "shelter", "ridge", "woods")
A = len(CHOICES)
ROWS = N*A
ALL = 3*SIZE
FACTORIAL = ("neither", "stress", "action", "both")
CHECKS = ("fast", "fixed", "fixed_route", "survival", "survival_route")
# bit weights 8, 4, 2, 1 correspond to food, injury, predator and habitat
BITS = np.array(list(product((0, 1), repeat=4)), dtype=int)
RISK_ROUTE = (.32, .16)


def crossing_evidence(cue, state, action, still_near):
    """0 unknown, 1 ridge, 2 woods. Only attempted escapes reveal information."""
    if not state.near or action < 3:
        return cue
    return 1 + ((action - 3) ^ int(still_near))


@lru_cache(maxsize=1)
def physics():
    """Independent draws. The hidden crossing only affects continued danger."""
    chances = np.zeros((ROWS, 4))
    dest = np.zeros((ROWS, 16), dtype=int)
    pay = np.zeros((ROWS, 16, 3))
    for r in range(ROWS):
        s, a = STATES[r//A], r % A
        food = (.88 if s.rich else .24, .64 if s.patch else .49, 0., 0., 0.)[a]
        attack = ((.04, .17, 0., .05, .02), (.33, .55, 0., .18, .06))[s.near][a]
        attack *= 1.2 if s.patch else .8
        # Near crossings use a placeholder here. Training and replay supply their own law.
        near = ((.30, .42, .15, .16, .08), (.72, .82, .80, .50, .50))[s.near][a]
        rich = (.87 if s.rich else .13) if a < 3 else (.88, .60)[a-3]
        chances[r] = food, attack, near, rich
        for j, (found, hit, predator, plentiful) in enumerate(BITS.tolist()):
            meal = min((2, 4, 0, 0, 0)[a] * found, 7-s.energy)
            heal = int(a == 2 and s.health < 3)
            energy = s.energy - 1 + meal
            health = s.health - hit + heal
            after = State(s.patch ^ int(a >= 3), energy, health, plentiful, predator)
            d = KILLED if not health else STARVED if not energy else INDEX[after]
            dest[r, j] = d
            o = Outcome(0., d, meal, hit, heal)
            for k, reward in enumerate((ARMS[-1], GRID[1], ARMS[0])):
                if a < 3 or k == 2:
                    pay[r, j, k] = reward.value(s, min(a, 3), o)
                else:
                    # Only exposure differs from the original movement reward.
                    safe = reward.value(s, 2, o)
                    exposure = reward.value(s, 3, o) - safe
                    pay[r, j, k] = safe + exposure * RISK_ROUTE[a-3]/EXPOSURE[3]
    return chances, dest, pay


def training_chance(cue, action):
    """Simulator marginal over unobserved prior route and a possible reversal."""
    if cue == 0:
        return .5
    # From a uniform prior, a clear outcome favors the attempted route with probability .94.
    matches = .94*.8 + .06*.2
    good = matches if cue == action-2 else 1-matches
    return .94*good + .06*(1-good)


@lru_cache(maxsize=1)
def design():
    p, d, _ = physics()
    rates = np.tile(p, (3, 1))
    dependent = np.array([s.near and a >= 3 for s in STATES for a in range(A)], bool)
    for cue in range(3):
        for row in np.flatnonzero(dependent):
            rates[cue*ROWS+row, 2] = 1-training_chance(cue, row % A)
    prob = np.where(BITS[None, :, :], rates[:, None, :], 1-rates[:, None, :]).prod(axis=2)
    if not np.allclose(prob.sum(axis=1), 1):
        raise ArithmeticError("Transition law is not normalized")
    rows, bins = np.nonzero(prob)
    src, target, slot = [], [], []
    for row, j in zip(rows.tolist(), bins.tolist(), strict=True):
        r = row % ROWS
        state, a = STATES[r//A], r % A
        if d[r, j] >= N:
            continue
        after = STATES[d[r, j]]
        cue = crossing_evidence(row//ROWS, state, a, after.near)
        for z in range(4):
            src.append((row//ROWS)*SIZE*A + z*ROWS + r)
            load = next_load(z, state, a, after)
            target.append(cue*SIZE + load*N + d[r, j])
            slot.append(row*16 + j)
    cost = np.array([extra_cost(s, min(a, 3), z)[3] *
                     (RISK_ROUTE[a-3]/EXPOSURE[3] if a >= 3 else 1.)
                     for z in range(4) for s in STATES for a in range(A)])
    return prob, dependent, np.array(src), np.array(target), np.array(slot), cost


def empirical(seed):
    prob, dependent, src, dst, slot, cost = design()
    rng = np.random.default_rng(seed)
    weights = np.zeros_like(prob)
    for i, row in enumerate(prob):
        nz = row > 0
        weights[i, nz] = rng.multinomial(SAMPLES, row[nz])/SAMPLES
    w = weights.reshape(3, ROWS, 16)
    w[:, ~dependent] = w[:, ~dependent].mean(axis=0)
    value = (w[:, :, :, None]*physics()[2][None]).sum(axis=2)
    pay = np.tile(value, (1, 4, 1)).reshape(ALL*A, 3)
    pay[:, 0] -= np.tile(cost, 3)
    # Report estimated clearance conditional on a nonfatal crossing.
    live = physics()[1] < N
    rates = {}
    for cue in range(3):
        for a in (3, 4):
            keep = dependent & (np.arange(ROWS) % A == a)
            mass = w[cue, keep]*live[keep]
            rates[f"clear_{cue}_{a}"] = float(mass[:, BITS[:, 2] == 0].sum()/mass.sum())
    return src, dst, weights.ravel()[slot], pay, rates


def pool(q):
    """Across the three equally sampled histories, preserving state and action."""
    return np.broadcast_to(q.mean(axis=0), q.shape)


def actor(batch, reward, informed):
    src, dst, mass, pay, _ = batch
    v = np.zeros(ALL)
    for _ in range(UPDATES):
        future = np.bincount(src, mass*v[dst], minlength=ALL*A)
        q = (pay[:, reward]+GAMMA*future).reshape(3, SIZE, A)
        if not informed:
            q = pool(q)
        v = q.max(axis=2).ravel()
    return q.argmax(axis=2).ravel()


def regulator(batch, policy, informed):
    """Clearing sets incoming load to zero before the action and next stress update."""
    src, dst, mass, pay, _ = batch
    use = policy[src//A] == src % A
    rows, after, p = src[use]//A, dst[use], mass[use]
    base = pay[np.arange(ALL)*A + policy, 2]
    v = np.zeros(ALL)
    for _ in range(UPDATES):
        future = np.bincount(rows, p*v[after], minlength=ALL)
        keep = (base + GAMMA*future).reshape(3, SIZE)
        if not informed:
            keep = pool(keep)
        reset = np.tile(keep[:, :N], (1, 4))
        v = np.maximum(keep, reset).ravel()
    return (reset > keep).ravel()


def train_one(seed):
    batch = empirical(seed)
    blind, informed = [actor(batch, 0, flag) for flag in (False, True)]
    row = dict(seed=seed, **batch[-1])
    for name, p in (("pooled", blind), ("aware", informed)):
        row[name] = "".join(map(str, p))
    for i, name in enumerate(FACTORIAL):
        gate = regulator(batch, informed if i >= 2 else blind, i % 2 == 1)
        row[name] = "".join(map(str, gate.astype(int)))
    for i, name in enumerate(CHECKS[1:]):
        p = actor(batch, 1+i//2, i % 2 == 1)
        row[name] = "".join(map(str, p))
    return row


def run_colab(source_id):
    import zipfile
    from google.colab import files

    start = datetime.now(timezone.utc)
    rows = []
    for seed in (*VALIDATION, *SEEDS):
        rows.append(train_one(seed))
        if len(rows) % 8 == 0:
            print(f"{len(rows)} of {len(SEEDS)+len(VALIDATION)} policy sets trained", flush=True)
    metadata = dict(runtime="Google Colab", python=platform.python_version(), numpy=np.__version__,
                    source_sha256=source_id, started_utc=start.isoformat(),
                    ended_utc=datetime.now(timezone.utc).isoformat(), seeds=len(rows))
    folder = Path("/content") / BUNDLE
    folder.mkdir(exist_ok=True)
    with (folder/"policies.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder/"runtime.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf8")
    output = folder.with_suffix(".zip")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("policies.csv", "runtime.json"):
            archive.write(folder/name, arcname=name)
    print(metadata, flush=True)
    print(output.name, output.stat().st_size, "bytes", flush=True)
    files.download(str(output))

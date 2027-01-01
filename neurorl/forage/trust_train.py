"""Learn when to give the escape forecast a say in flight timing on Google Colab."""

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .confidence import Belief, Model, decode
from .confidence_train import confidence_row
from .routes import RIDGE, WOODS, lookup
from .routes_train import A
from .world import HORIZON, N, STARTS, STATES

TRUST_SEEDS = range(17200, 17296)
TRUST_NAME = "neurorl_trust_17200"
TRAIN_PATHS = 8192
PENALTY = 128.
# Confidence, energy, recent danger and time since a successful escape.
LEVELS_TRUST = (3, 6, 3, 4)
CONTEXTS = int(np.prod(LEVELS_TRUST))
CONTEXT_GRID = np.array(list(np.ndindex(LEVELS_TRUST)), dtype=np.int16)
GATES = dict(full=(0, 1, 2, 3), confidence=(0,), no_hunger=(0, 2, 3),
             no_danger=(0, 1, 3), no_time=(0, 1, 2), no_confidence=(1, 2, 3))
ENERGY = np.array([s.energy for s in STATES], dtype=np.int16)
DANGER = np.array([0 if x == 0 else 1 if x.bit_count() <= 2 else 2
                   for x in range(16)], dtype=np.int16)


def context(physical, forecast, recent, elapsed):
    best = np.maximum(forecast, 1-forecast)
    strength = np.where(best < .6, 0, np.where(best < .7, 1, 2))
    age = np.where(elapsed == 0, 0, np.where(elapsed <= 3, 1, np.where(elapsed <= 9, 2, 3)))
    return ((strength*6+ENERGY[physical]-1)*3+DANGER[recent])*4+age


def advance_history(recent, elapsed, near, cleared):
    # Bit zero is the just-completed turn. Zero elapsed means no success so far.
    return ((recent*2+near) % 16, np.where(cleared, 1, elapsed+(elapsed > 0)))


def proposals(table, physical, z, forecast):
    """The exact same two proposals as in the previous full-memory experiment."""
    reset = table["gate"][physical+N*z]
    kept = np.where(reset, 0, z)
    key = physical+N*kept
    base = table["base"][key]
    adv, slope = table["advantages"], table["slopes"]
    gap = forecast-.5
    ridge = adv[key, 0]+gap*slope[key, 0]
    woods = adv[key, 1]-gap*slope[key, 1]
    route = np.where(ridge >= woods, RIDGE, WOODS)
    eligible = (physical % 2 == 1) & (forecast != .5)
    split = np.where(eligible & (base >= RIDGE), route, base)
    joint = np.where(eligible, np.where(np.maximum(ridge, woods) > 0, route,
                                        table["stay"][key]), base)
    return kept, base, split.astype(np.int16), joint.astype(np.int16)


def transition(state, physical, kept, action, memory, favored, good, draws):
    """Hidden routes are used only by the environment. All feedback follows action."""
    p, dest, loads = lookup()
    live = state < N
    cross = live & (physical % 2 == 1) & (action >= RIDGE)
    r = physical*A+action
    right = (action == RIDGE) == favored
    risk = np.where(cross, np.where(right, 1-good, good), p[2, r])
    threat = draws[2] < risk
    hurt = draws[1] < p[1, r]
    j = 8*(draws[0] < p[0, r])+4*hurt+2*threat+(draws[3] < p[3, r])
    state = np.where(live, dest[r, j], state)
    seen = cross & (state < N)
    memory.update(seen, (action == RIDGE) ^ threat)
    return state, loads[kept, r, j], seen & ~threat


def training_world(seed, n):
    if n % len(STARTS):
        raise ValueError("Training starts must be balanced")
    rng = np.random.default_rng(seed+1200000)
    good = rng.choice([.72, .96], size=n)
    favored = np.empty((HORIZON, n), dtype=bool)
    favored[0] = rng.random(n) < .5
    for t in range(1, HORIZON):
        favored[t] = favored[t-1] ^ (rng.random(n) < .035)
    return good, favored, rng.random((HORIZON, 4, n))


def paired_outcomes(row, n=TRAIN_PATHS):
    """Take one joint action in each copy, then follow split with its own belief."""
    table, model = decode(row), Model.read(row)
    good, favored, draws = training_world(int(row["seed"]), n)
    state = np.repeat(STARTS, n//len(STARTS)).astype(np.int16)
    z, recent, elapsed = np.zeros((3, n), dtype=np.int16)
    memory = Belief(model, (n,))
    copies = []
    for t in range(HORIZON):
        physical = np.where(state < N, state, 0)
        forecast = memory.forecast()
        kept, _, split, joint = proposals(table, physical, z, forecast)
        i = np.flatnonzero(split != joint)
        if i.size:
            key = context(physical[i], forecast[i], recent[i], elapsed[i])
            # Direction 0 starts a crossing, 1 cancels it.
            key += CONTEXTS*(joint[i] < RIDGE)
            copies.append((i, np.full_like(i, t), key, state[i], kept[i], joint[i],
                           *(v[i] for v in memory.mass)))
        state, z, cleared = transition(state, physical, kept, split, memory,
                                       favored[t], good, draws[t])
        recent, elapsed = advance_history(recent, elapsed, physical % 2 == 1, cleared)
    if not copies:
        return np.zeros((2, CONTEXTS, 4), dtype=np.int64)
    original = state < N
    path, start, key, state, kept, action, *mass = (np.concatenate(v) for v in zip(*copies, strict=True))
    memory = Belief(model, state.shape)
    memory.mass = tuple(mass)
    # Copies are ordered by start turn. Drop a suffix when those episodes reach 60.
    survived = np.zeros(len(path), dtype=bool)
    for step in range(HORIZON):
        end = np.searchsorted(start, HORIZON-step)
        if not end:
            break
        t, j = start[:end]+step, path[:end]
        state = state[:end]
        physical = np.where(state < N, state, 0)
        memory.mass = tuple(v[:end] for v in memory.mass)
        if step:
            kept, _, action, _ = proposals(table, physical, z[:end], memory.forecast())
        state, z, _ = transition(state, physical, kept, action, memory,
                                 favored[t, j], good[j], draws[t, :, j].T)
        survived[:end] = state < N
    # Four outcomes in order: both die, joint saves, joint costs, both live.
    label = 2*original[path].astype(int)+survived
    return np.bincount(4*key+label, minlength=8*CONTEXTS).reshape(2, CONTEXTS, 4)


def design_matrix(features):
    columns = [np.ones((CONTEXTS, 1))]
    for j in features:
        columns.append(np.eye(LEVELS_TRUST[j])[CONTEXT_GRID[:, j]])
    return np.hstack(columns)


def gate_scores(tally, features):
    """Exact ridge sufficient statistics from paired wins, losses and ties."""
    x = design_matrix(features)
    regularizer = np.eye(x.shape[1])*PENALTY
    regularizer[0, 0] = 0
    estimates = np.zeros((2, CONTEXTS))
    for direction, counts in enumerate(tally):
        weight = counts.sum(axis=1)
        if weight.sum():
            lhs = x.T@(weight[:, None]*x)+regularizer
            rhs = x.T@(counts[:, 1]-counts[:, 2])
            estimates[direction] = x@np.linalg.solve(lhs, rhs)
    return estimates


def train_trust(seed):
    row = confidence_row(seed)
    tally = paired_outcomes(row)
    for name, features in GATES.items():
        score = gate_scores(tally, features)
        row[name] = "".join(map(str, (score.ravel() > 0).astype(int)))
    row["paired"] = " ".join(map(str, tally.ravel()))
    return row


def run_trust_colab(source_id):
    import zipfile
    from google.colab import files

    start = datetime.now(timezone.utc)
    rows = []
    for seed in TRUST_SEEDS:
        rows.append(train_trust(seed))
        if len(rows) % 4 == 0:
            print(f"Fitted {len(rows)} of {len(TRUST_SEEDS)} seed sets", flush=True)
    receipt = dict(runtime="Google Colab", python=platform.python_version(), numpy=np.__version__,
                   source_sha256=source_id, started_utc=start.isoformat(),
                   ended_utc=datetime.now(timezone.utc).isoformat(), seeds=len(rows),
                   training_paths_per_seed=TRAIN_PATHS, penalty=PENALTY)
    folder = Path("/content")/TRUST_NAME
    folder.mkdir(exist_ok=True)
    with (folder/"policies.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder/"runtime.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
    output = folder.with_suffix(".zip")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("policies.csv", "runtime.json"):
            archive.write(folder/name, arcname=name)
    print(receipt, flush=True)
    print(output.name, output.stat().st_size, "bytes", flush=True)
    files.download(str(output))

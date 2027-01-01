"""Paired training for meal opportunity costs and escape decisions."""

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .confidence import Belief, Model, decode
from .confidence_train import confidence_row
from .routes import RIDGE
from .trust_train import (CONTEXT_GRID, CONTEXTS, ENERGY, LEVELS_TRUST, PENALTY, TRAIN_PATHS,
                          advance_history, context, gate_scores, proposals, training_world, transition)
from .world import HORIZON, N, STARTS, STATES

MEAL_SEEDS = range(18200, 18328)
MEAL_NAME = "neurorl_meals_18200"
HEALTH = np.array([s.health-1 for s in STATES], dtype=int)
PATCH = np.array([s.patch for s in STATES], dtype=int)
RICH = np.array([s.rich for s in STATES], dtype=int)
WIDTHS = (*LEVELS_TRUST, 3, 2, 2, 3, 2, 36)
OFFSETS = 1+np.cumsum((0, *WIDTHS[:-1]))
COLUMNS = 1+sum(WIDTHS)


def alternative(table, model, snapshot, world, block_food):
    """Follow an alternative for one turn. Resume split with branch-specific history."""
    path, start, _, state, kept, split, joint, *mass = snapshot
    rates, favored, draws = world
    if block_food:
        action = np.minimum(split, joint)
    else:
        action = joint
    if len(path) == 0:
        return np.zeros(0, dtype=np.int8)
    memory = Belief(model, state.shape)
    memory.mass = tuple(mass)
    survived = np.zeros(len(path), dtype=np.int8)
    for step in range(HORIZON):
        end = np.searchsorted(start, HORIZON-step)
        if not end:
            break
        t, i = start[:end]+step, path[:end]
        state = state[:end]
        physical = np.where(state < N, state, 0)
        memory.mass = tuple(v[:end] for v in memory.mass)
        if step:
            kept, _, action, _ = proposals(table, physical, z[:end], memory.forecast())
        # Advanced indexing makes a fresh copy. Leave every other draw unchanged.
        u = draws[t, :, i].T
        if not step and block_food:
            u[0] = 1.
        state, z, _ = transition(state, physical, kept, action, memory,
                                 favored[t, i], rates[i], u)
        survived[:end] = state < N
    return survived


def paired_meals(row, world):
    """Collect decisions, then estimate the three outcomes using the same future events."""
    table, model = decode(row), Model.read(row)
    rates, favored, draws = world
    n = len(rates)
    if not n or n % len(STARTS):
        raise ValueError("Unbalanced starts")
    state = np.repeat(STARTS, n//len(STARTS)).astype(np.int16)
    z, recent, elapsed = np.zeros((3, n), dtype=np.int16)
    memory = Belief(model, (n,))
    snapshots = []
    for t in range(HORIZON):
        physical = np.where(state < N, state, 0)
        forecast = memory.forecast()
        kept, _, split, joint = proposals(table, physical, z, forecast)
        i = np.flatnonzero(split != joint)
        code = context(physical[i], forecast[i], recent[i], elapsed[i])
        snapshots.append((i, np.full_like(i, t), code, state[i], kept[i], split[i], joint[i],
                          *(v[i] for v in memory.mass)))
        state, z, cleared = transition(state, physical, kept, split, memory,
                                       favored[t], rates, draws[t])
        recent, elapsed = advance_history(recent, elapsed, physical % 2 == 1, cleared)
    batch = tuple(np.concatenate(v) for v in zip(*snapshots, strict=True))
    path, _, code, physical, _, split, joint = batch[:7]
    original = (state[path] < N).astype(np.int8)
    changed = alternative(table, model, batch, world, False)
    cancel = joint < RIDGE
    stay = np.minimum(split, joint)
    move = np.maximum(split, joint)
    normal = np.where(cancel, changed, original)
    crossed = np.where(cancel, original, changed)
    # Shelter cannot produce food. Its blocked branch is exactly the normal one.
    feeding = stay < 2
    blocked = normal.copy()
    blocked[feeding] = alternative(table, model, tuple(v[feeding] for v in batch), world, True)
    return dict(code=code, physical=physical, stay=stay, move=move, cancel=cancel,
                normal=normal, crossed=crossed, blocked=blocked)


def meal_cell(physical, stay):
    return ((ENERGY[physical]-1)*3+stay)*2+RICH[physical]


def indicators(code, physical, stay, move):
    """Indices of active coefficients. No outcomes or hidden variables."""
    fields = (*CONTEXT_GRID[code].T, HEALTH[physical], PATCH[physical], RICH[physical],
              stay, move-RIDGE, meal_cell(physical, stay))
    return np.column_stack(fields)+OFFSETS


def meal_table(cell, diff):
    count = np.bincount(cell, minlength=36).reshape(18, 2)
    gain = np.bincount(cell, weights=diff, minlength=36).reshape(18, 2)
    parent = gain.sum(axis=1)/(count.sum(axis=1)+PENALTY)
    return ((gain+PENALTY*parent[:, None])/(count+PENALTY)).ravel()


def fit_regressions(indices, cancel, y):
    """Shared design, two targets. Column 0 uses regular meals, 1 uses blocked meals."""
    coeff = np.zeros((2, COLUMNS, 2))
    reg = np.eye(COLUMNS)*PENALTY
    reg[0, 0] = 0
    for d in range(2):
        pick = cancel == d
        if not pick.any():
            continue
        x = np.zeros((int(pick.sum()), COLUMNS))
        x[:, 0] = 1.
        x[np.arange(len(x))[:, None], indices[pick]] = 1.
        coeff[d] = np.linalg.solve(x.T@x+reg, x.T@y[pick])
    return coeff


def encode_values(arr):
    return " ".join(format(float(x), ".17g") for x in arr.ravel())


def fit_meals(seed):
    row = confidence_row(seed)
    data = paired_meals(row, training_world(seed, TRAIN_PATHS))
    code, physical, stay, move, cancel = (data[k] for k in ("code", "physical", "stay", "move", "cancel"))
    normal, crossed, blocked = (data[k] for k in ("normal", "crossed", "blocked"))
    original = np.where(cancel, crossed, normal)
    changed = np.where(cancel, normal, crossed)
    label = 2*original+changed
    counts = np.bincount(4*(code+cancel*CONTEXTS)+label, minlength=8*CONTEXTS)
    tally = counts.reshape(2, CONTEXTS, 4)
    for name, features in (("full", (0, 1, 2, 3)), ("confidence", (0,))):
        score = gate_scores(tally, features)
        row[name] = "".join(map(str, (score.ravel() > 0).astype(int)))
    row["paired"] = " ".join(map(str, counts))
    cell = meal_cell(physical, stay)
    row["meal_counts"] = " ".join(map(str, np.bincount(4*cell+2*normal+blocked, minlength=144)))
    row["cost"] = encode_values(meal_table(cell, normal-blocked))
    x = indicators(code, physical, stay, move)
    y = np.column_stack((crossed-normal, crossed-blocked))
    row["coeff"] = encode_values(fit_regressions(x, cancel, y))
    row["directions"] = "".join(map(str, (tally.sum(axis=(1, 2)) > 0).astype(int)))
    return row


def run_meals_colab(source_id):
    import zipfile
    from google.colab import files

    start = datetime.now(timezone.utc)
    rows = []
    for seed in MEAL_SEEDS:
        rows.append(fit_meals(seed))
        if len(rows) % 4 == 0:
            print(f"Fitted {len(rows)} of {len(MEAL_SEEDS)} seed sets", flush=True)
    receipt = dict(runtime="Google Colab", python=platform.python_version(), numpy=np.__version__,
                   source_sha256=source_id, started_utc=start.isoformat(),
                   ended_utc=datetime.now(timezone.utc).isoformat(), seeds=len(rows),
                   training_paths_per_seed=TRAIN_PATHS, penalty=PENALTY)
    folder = Path("/content")/MEAL_NAME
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

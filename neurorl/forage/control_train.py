"""Fit physical policies and learned stress resets. The notebook bundles this source."""

import csv
import json
import platform
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from .world import ARMS, GAMMA, GRID, N, STARTS, STATES, transitions
from .stress import SIZE, extra_cost, next_load

SEEDS = range(14100, 14196)
TRAIN_STAY = (.65, .05)
TEST_STAY = {"low": .50, "high": .20}
PROBE_STARTS = tuple(i for i in STARTS if STATES[i].near)
SAMPLES_PER_CONDITION = 96
UPDATES = 100
INDEX4 = np.arange(SIZE)
BUNDLE = "neurorl_control_14100"


@lru_cache(maxsize=12)
def design(stay, world="standard"):
    """Padded outcome lists. Retain terminal rewards but zero their bootstrap."""
    shape = (4*N, 16)
    prob = np.zeros(shape)
    dest = np.full(shape, N, dtype=int)
    pay = np.zeros((*shape, 3))
    for row in range(4*N):
        s, a = STATES[row//4], row % 4
        for j, o in enumerate(transitions(s, a, world, move_stay=stay)):
            prob[row, j], dest[row, j] = o.probability, o.dest
            pay[row, j] = [r.value(s, a, o) for r in (ARMS[-1], ARMS[0], GRID[1])]
    assert np.allclose(prob.sum(axis=1), 1)
    return prob, dest, pay


@lru_cache(maxsize=1)
def augmented():
    """Same possible outcomes in both conditions, including zero-count outcomes."""
    _, d, _ = design(TRAIN_STAY[0])
    src, j = np.nonzero(d < N)
    target = d[src, j]
    before = np.concatenate([z*4*N + src for z in range(4)])
    after = np.array([next_load(z, STATES[r//4], r % 4, STATES[k])*N + k
                      for z in range(4) for r, k in zip(src, target, strict=True)])
    penalty = np.array([extra_cost(s, a, z)[3] for z in range(4)
                        for s in STATES for a in range(4)])
    return before, after, np.tile(j, 4), penalty


def empirical(stay, rng):
    p, d, pay = design(stay)
    assert np.array_equal(d, design(TRAIN_STAY[0])[1])
    weights = np.zeros_like(p)
    for i, row in enumerate(p):
        nz = row > 0
        weights[i, nz] = rng.multinomial(SAMPLES_PER_CONDITION, row[nz]) / SAMPLES_PER_CONDITION
    live, quiet = np.nonzero((d < N) & (d % 2 == 0))
    clear = np.bincount(live, weights[live, quiet], minlength=4*N).reshape(N, 4)
    control = (clear[list(PROBE_STARTS), 3] - clear[list(PROBE_STARTS), 0]).mean()
    return weights, (weights[:, :, None]*pay).sum(axis=1), float(control)


def probes(stay, rng):
    """Observe outcomes on independent, balanced trials. No access to test rewards."""
    p, d, _ = design(stay)
    trials = []
    for _ in range(16):
        for s in rng.permutation(PROBE_STARTS):
            pair = {}
            for a in rng.permutation([0, 3]):
                row = s*4 + a
                result = rng.choice(d[row], p=p[row])
                pair[a] = 1 - STATES[result].near
            trials.append(str(pair[3]) + str(pair[0]))
    return "".join(trials)


def ordinary(weights, reward):
    src, dst, j, penalty = augmented()
    mass = weights[src % (4*N), j]
    pay = np.tile(reward, 4) - penalty
    value = np.zeros(SIZE)
    for _ in range(UPDATES):
        expected = np.bincount(src, mass*value[dst], minlength=SIZE*4)
        q = (pay + GAMMA*expected).reshape(SIZE, 4)
        value = q.max(axis=1)
    return q.argmax(axis=1)


def physical(weights, reward):
    _, d, _ = design(TRAIN_STAY[0])
    value = np.zeros(N + 2)
    for _ in range(UPDATES):
        q = (reward + GAMMA*(weights*value[d]).sum(axis=1)).reshape(N, 4)
        value[:N] = q.max(axis=1)
    return q.argmax(axis=1)


def reset_advantage(policy, weights, reward):
    """Solve the two-decision problem. Clearing changes both action and carryover."""
    src, dst, j, _ = augmented()
    used = policy[src//4] == src % 4
    rows, targets = src[used], dst[used]
    mass = weights[rows % (4*N), j[used]]
    pay = reward[(INDEX4 % N)*4 + policy]
    value = np.zeros(SIZE)
    for _ in range(UPDATES):
        # Keeping at load zero equals clearing at any load with this physical state.
        keep = pay + GAMMA*np.bincount(rows//4, mass*value[targets], minlength=SIZE)
        clear = keep[INDEX4 % N]
        value = np.maximum(keep, clear)
    return clear - keep


def encode(values):
    return "".join(map(str, values))


def train_one(seed):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    low, high = [empirical(p, streams[i]) for i, p in enumerate(TRAIN_STAY)]
    pooled = ((low[0]+high[0])/2, (low[1]+high[1])/2)
    policy = ordinary(pooled[0], pooled[1][:, 0])
    row = dict(seed=seed, memory=encode(policy), anchor_low=low[2], anchor_high=high[2])
    for i, name in enumerate(("survival", "fixed"), start=1):
        row[name] = encode(physical(pooled[0], pooled[1][:, i]))
    for name, batch in zip(("low", "high", "blind"), (low, high, pooled), strict=True):
        advantage = reset_advantage(policy, batch[0], batch[1][:, 1])
        row["gain_"+name] = " ".join(format(float(x), ".12g") for x in advantage)
    for i, (name, stay) in enumerate(TEST_STAY.items()):
        row["trials_"+name] = probes(stay, streams[i+2])
    return row


def run_colab(source_id):
    """Download a small training record. No Drive mount or GitHub access required."""
    import zipfile
    from google.colab import files
    start = datetime.now(timezone.utc)
    rows = []
    for seed in SEEDS:
        rows.append(train_one(seed))
        if len(rows) % 16 == 0:
            print(f"{len(rows)} of {len(SEEDS)} paired seeds trained", flush=True)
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

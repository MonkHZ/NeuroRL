"""Learn the survival value of acting on a route forecast using paired decisions."""

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .confidence import Belief, Model, decode
from .confidence_train import confidence_row
from .routes import RIDGE
from .trust_train import ENERGY, TRAIN_PATHS, proposals, transition
from .world import HORIZON, N, STARTS, STATES

HISTORY_VALID = range(20100, 20132)
HISTORY_TEST = range(20200, 20328)
HISTORY_EXPORT = "neurorl_history_20100"
PENALTIES = (32, 128, 512)
MODELS = ("context", "confidence", "history")
SETTINGS = tuple(f"{phase}_{noise}_{pace}" for phase in ("steady", "change")
                 for noise in ("clear", "noisy") for pace in ("slow", "fast"))
HEALTH = np.array([s.health-1 for s in STATES], dtype=int)
PATCH = np.array([s.patch for s in STATES], dtype=int)
ABUNDANT = np.array([s.rich for s in STATES], dtype=int)
# Action pair, energy, health, patch, abundance, stress, life stage, pair x energy.
BASIC = (8, 6, 3, 2, 2, 4, 3, 48)
# Confidence, reliability, count, recency, latest two signs. Each also interacts with pair.
SIGNALS = (4, 3, 3, 3, 3)
WIDTHS = (*BASIC, *(n for width in SIGNALS for n in (width, 8*width)))
OFFSETS = 1+np.cumsum((0, *WIDTHS[:-1]))
DIMS = (1+sum(BASIC), 1+sum(BASIC)+9*SIGNALS[0], 1+sum(WIDTHS))


def environment(seed, n, mode=None, probe=False):
    """Construct hidden physics. Boundary is zero-based, 60 means no parameter change."""
    if n <= 0 or n % (2*len(STARTS)):
        raise ValueError("Balance both routes within each start")
    if mode is None:
        rng = np.random.default_rng(seed+4_000_000)
        clear, slow, changing = rng.random((3, n)) < .5
        boundary = np.where(changing, rng.integers(15, 45, n), HORIZON)
        rates, hazards = (.68, .96), (.01, .12)
    else:
        index = SETTINGS.index(mode)
        rng = np.random.default_rng(seed+5_000_000+10_000*index+100_000*int(probe))
        phase, noise, pace = mode.split("_")
        clear, slow = noise == "clear", pace == "slow"
        boundary = rng.integers(20, 40, n) if phase == "change" else np.full(n, HORIZON)
        rates, hazards = (.70, .94), (.005, .14)
    switched = np.arange(HORIZON)[:, None] >= boundary
    good = np.where(clear ^ switched, rates[1], rates[0])
    hazard = np.where(slow ^ switched, hazards[0], hazards[1])
    favored = np.empty_like(switched)
    favored[0] = np.tile(np.repeat([True, False], n//(2*len(STARTS))), len(STARTS))
    for t in range(1, HORIZON):
        favored[t] = favored[t-1] ^ (rng.random(n) < hazard[t])
    return good, favored, rng.random((HORIZON, 4, n)), boundary


class Evidence:
    """Visible signals in addition to the original route filter."""
    def __init__(self, shape):
        self.count, self.age, self.last, self.match = np.zeros((4, *shape), dtype=np.int16)

    def observe(self, seen, act, cleared):
        # A successful ridge or failed woods attempt signals ridge, and conversely.
        sign = np.where((act == RIDGE) == cleared, 1, -1)
        pair = np.where(self.count == 0, 0, 1+(self.last == sign))
        self.match = np.where(seen, pair, self.match)
        self.last = np.where(seen, sign, self.last)
        self.age = np.where(seen, 1, self.age+(self.count > 0))
        self.count += seen


def advice(table, physical, z, forecast, count):
    kept, base, split, joint = proposals(table, physical, z, forecast)
    cancel = (joint < RIDGE) & (split >= RIDGE)
    history = np.where(count > 0, np.where(cancel, joint, split), base)
    return kept, base, history


def features(t, p, kept, base, suggestion, forecast, reliable, count, age, match):
    """Active indicator indices for disagreements only. No simulation labels."""
    kind = (base-RIDGE)*4+np.minimum(suggestion, RIDGE)
    energy = ENERGY[p]-1
    fields = [kind, energy, HEALTH[p], PATCH[p], ABUNDANT[p], kept,
              np.full_like(p, t//20), kind*6+energy]
    signals = (np.searchsorted([.60, .70, .80], np.maximum(forecast, 1-forecast), side="right"),
               np.searchsorted([.35, .65], reliable, side="right"),
               np.searchsorted([2, 4], count, side="right"),
               np.searchsorted([3, 9], age, side="right"), match)
    for x, width in zip(signals, SIGNALS, strict=True):
        fields.extend((x, kind*width+x))
    return np.column_stack(fields)+OFFSETS


def observe_features(t, p, kept, base, suggestion, forecast, memory, signals, index):
    high = memory.mass[2][index]+memory.mass[3][index]
    return features(t, p[index], kept[index], base[index], suggestion[index], forecast[index],
                    high, signals.count[index], signals.age[index], signals.match[index])


class NoFilter:
    """Base continuation never consults the forecast."""
    def update(self, seen, ridge):
        pass


def counterfactual(table, world, path, start, state, kept, action):
    good, favored, draws, _ = world
    alive = np.zeros(len(path), dtype=np.int8)
    for offset in range(HORIZON):
        end = np.searchsorted(start, HORIZON-offset)
        if not end:
            break
        t, i = start[:end]+offset, path[:end]
        state = state[:end]
        physical = np.where(state < N, state, 0)
        if offset:
            z = z[:end]
            kept = np.where(table["gate"][physical+N*z], 0, z)
            action = table["base"][physical+N*kept]
        state, z, _ = transition(state, physical, kept, action, NoFilter(),
                                 favored[t, i], good[t, i], draws[t, :, i].T)
        alive[:end] = state < N
    return alive


def training_pairs(row, world):
    good, favored, draws, boundary = world
    n = len(boundary)
    table = decode(row)
    state = np.repeat(STARTS, n//len(STARTS)).astype(np.int16)
    memory = Belief(Model.read(row), (n,))
    signals = Evidence((n,))
    z = np.zeros_like(state)
    snapshots = []
    for t in range(HORIZON):
        p = np.where(state < N, state, 0)
        forecast = memory.forecast()
        kept, base, suggestion = advice(table, p, z, forecast, signals.count)
        j = np.flatnonzero(base != suggestion)
        x = observe_features(t, p, kept, base, suggestion, forecast, memory, signals, j)
        snapshots.append((j, np.full_like(j, t), state[j], kept[j], suggestion[j], x))
        state, z, cleared = transition(state, p, kept, base, memory, favored[t], good[t], draws[t])
        signals.observe((p % 2 == 1) & (base >= RIDGE) & (state < N), base, cleared)
    path, start, physical, kept, action, idx = (np.concatenate(v) for v in zip(*snapshots, strict=True))
    alternative = counterfactual(table, world, path, start, physical, kept, action)
    gain = alternative-(state[path] < N).astype(np.int8)
    return idx, gain, start, boundary[path], action


def fit_models(idx, gain):
    # Models differ only in which indicator columns they see and their validated penalty.
    if not len(idx):
        raise ValueError("No disputed decisions")
    x = np.zeros((len(idx), DIMS[-1]))
    x[:, 0] = 1
    x[np.arange(len(x))[:, None], idx] = 1
    gram, rhs = x.T@x, x.T@gain
    output = np.zeros((len(MODELS), len(PENALTIES), DIMS[-1]))
    for i, width in enumerate(DIMS):
        eye = np.eye(width)
        eye[0, 0] = 0.
        for j, penalty in enumerate(PENALTIES):
            output[i, j, :width] = np.linalg.solve(gram[:width, :width]+penalty*eye, rhs[:width])
    return output


def history_fit(seed):
    row = confidence_row(seed)
    idx, gain, *_ = training_pairs(row, environment(seed, TRAIN_PATHS))
    fit = fit_models(idx, gain)
    row["history_coeff"] = " ".join(format(float(x), ".17g") for x in fit.ravel())
    row.update(disputes=len(gain), saved=int((gain > 0).sum()), lost=int((gain < 0).sum()))
    return row


def run_history_colab(source_id):
    import zipfile
    from google.colab import files

    start = datetime.now(timezone.utc)
    folder = Path("/content")/HISTORY_EXPORT
    folder.mkdir(exist_ok=True)
    splits = (("validation.csv", HISTORY_VALID), ("policies.csv", HISTORY_TEST))
    for filename, seeds in splits:
        with (folder/filename).open("w", encoding="utf8", newline="") as f:
            for i, seed in enumerate(seeds, 1):
                row = history_fit(seed)
                if i == 1:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if i % 8 == 0:
                    print(f"{filename} fitted {i}/{len(seeds)}", flush=True)
    receipt = dict(runtime="Google Colab", python=platform.python_version(), numpy=np.__version__,
                   source_sha256=source_id, started_utc=start.isoformat(),
                   ended_utc=datetime.now(timezone.utc).isoformat(),
                   validation_seeds=len(HISTORY_VALID), test_seeds=len(HISTORY_TEST),
                   training_paths_per_seed=TRAIN_PATHS, penalties=PENALTIES)
    (folder/"runtime.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
    output = folder.with_suffix(".zip")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("validation.csv", "policies.csv", "runtime.json"):
            archive.write(folder/name, arcname=name)
    print(receipt, flush=True)
    print(output.name, output.stat().st_size, "bytes", flush=True)
    files.download(str(output))

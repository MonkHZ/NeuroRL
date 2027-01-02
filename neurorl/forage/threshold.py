"""Validate and test minimum predicted survival benefits for additional escapes."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from .. import RESULTS
from . import meal_cost as prior
from .confidence import PRIMARY, TRIALS
from .meals_train import indicators
from .routes import RIDGE
from .study import save
from .threshold_train import TEST_THRESHOLD, VALIDATION_SEEDS
from .trust import MARGINS
from .world import N

FOLDER = RESULTS / "threshold"
# Integer basis points, with 100 basis points equal to a percentage point.
GRID = dict(zero=0, bp25=25, bp50=50, bp100=100, bp200=200, bp400=400)
CUTS = np.array(list(GRID.values()))/10000
GATES = (*GRID, "simple_veto", "direct")
ARMS = (*GATES, "split", "joint", "neither", "fixed", "survival")
REFERENCES = ("zero", "simple_veto", "neither")
ACTIONS = ("gather", "hunt", "shelter")


def predicted(params, code, physical, stay, move, cancel):
    """The original Direct regression for normal feeding, in probability units."""
    coeff = params[1][:, :, 0]
    idx = indicators(code, physical, stay, move)
    d = cancel.astype(int)
    return coeff[d, 0]+coeff[d[:, None], idx].sum(axis=1)


def choices(params, code, physical, split, joint):
    cancel = joint < RIDGE
    estimate = predicted(params, code, physical, np.minimum(split, joint),
                         np.maximum(split, joint), cancel)
    supported = params[2][cancel.astype(int)]
    # Even an unsupported cancellation is accepted by the simple veto.
    grid = cancel | (supported & (estimate > CUTS[:, None]))
    direct = supported & np.where(cancel, estimate < 0, estimate > 0)
    return np.vstack((grid, cancel, direct))


def load(folder, validation):
    name, seeds = (("validation.csv", VALIDATION_SEEDS) if validation else
                   ("policies.csv", TEST_THRESHOLD))
    with (folder/name).open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["seed"]) for r in rows] != list(seeds):
        raise ValueError(f"Unexpected seed list in {name}")
    return rows


def evaluate(row, mode, trials, first=None, chosen=None):
    return prior.evaluate(row, mode, trials, first, gates=GATES, choose=choices,
                          compare=partial(first_differences, chosen=chosen))


def validate_seed(row):
    seed = int(row["seed"])
    output = []
    for world in PRIMARY:
        results, _ = evaluate(row, world, TRIALS[world])
        for arm in (*GRID, "simple_veto"):
            output.append(dict(seed=seed, world=world, arm=arm, **results[arm]))
    return output


def select(means):
    """Highest validation survival under the activity floor and both variety margins."""
    eligible = []
    for a, bp in GRID.items():
        if not bp or means[a]["starts"] < .01:
            continue
        if all(means[a][k]-means[ref][k] > MARGINS[k]
               for k in ("diversity", "stable") for ref in REFERENCES[:2]):
            eligible.append(a)
    chosen = max(eligible, key=lambda a: (means[a]["survival"], GRID[a]), default="bp25")
    return chosen, eligible


def validate(folder, workers):
    rows = load(folder, True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scored = [r for block in pool.map(validate_seed, rows) for r in block]
    save(folder/"validation_scores.csv", scored)
    fields = ("survival", "diversity", "stable", "starts", "skipped", "cancels")
    means = {a: {k: float(np.mean([r[k] for r in scored if r["arm"] == a])) for k in fields}
             for a in (*GRID, "simple_veto")}
    chosen, eligible = select(means)
    records = [dict(arm=a, basis_points=GRID.get(a, ""), **v, eligible=a in eligible,
                    selected=a == chosen, fallback=not eligible) for a, v in means.items()]
    save(folder/"selection.csv", records)
    print(f"Validation selected {GRID[chosen]} basis points. Eligible: {eligible}", flush=True)
    return chosen


def read_choice(folder):
    with (folder/"selection.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [r["arm"] for r in rows] != [*GRID, "simple_veto"]:
        raise ValueError("Invalid validation grid")
    means = {r["arm"]: {k: float(r[k]) for k in ("survival", "starts", "diversity", "stable")}
             for r in rows}
    chosen, eligible = select(means)
    if ([r["arm"] for r in rows if r["selected"] == "True"] != [chosen] or
            [r["arm"] for r in rows if r["eligible"] == "True"] != eligible):
        raise ValueError("Validation decision mismatch")
    return chosen


def first_differences(history, state, *, chosen):
    """Classify the first different action on matched histories. Count final outcomes."""
    a = ARMS.index(chosen)
    for ref in REFERENCES[:2]:
        b = ARMS.index(ref)
        differs = history[:, a] != history[:, b]
        t = differs.argmax(axis=0)
        n = np.arange(len(t))
        x, y = history[t, a, n], history[t, b, n]
        changed = differs.any(axis=0)
        crossing, stay = (y, x) if ref == "zero" else (x, y)
        if not np.array_equal(changed, (crossing >= RIDGE) & (stay < RIDGE)):
            raise AssertionError("First difference violates nested start thresholds")
        if np.any(state[a, ~changed] != state[b, ~changed]):
            raise AssertionError("Identical actions diverged")
        for j, label in enumerate((*ACTIONS, "same")):
            keep = changed & (stay == j) if label != "same" else ~changed
            live = state[a, keep] < N
            other = state[b, keep] < N
            yield dict(first=chosen, other=ref, alternative=label, episodes=int(keep.sum()),
                       first_only=int((live & ~other).sum()), other_only=int((~live & other).sum()))


def probe(row, mode):
    data = prior.probe_data(row, mode)
    params = prior.frozen(row)
    use = ~data["cancel"]
    action = data["stay"][use]
    gain = predicted(params, *(data[k][use] for k in ("code", "physical", "stay", "move", "cancel")))
    # Strict thresholds. A tie belongs to the bin ending at the cutoff.
    bins = np.searchsorted(CUTS, gain, side="left")
    delta = (data["crossed"]-data["normal"])[use]
    for k, name in enumerate(("nonpositive", *GRID)):
        for j, label in enumerate(ACTIONS):
            keep = (bins == k) & (action == j)
            if keep.any():
                yield dict(seed=int(row["seed"]), world=mode, above=name, alternative=label,
                           offers=int(keep.sum()), predicted_sum=round(float(gain[keep].sum()), 8),
                           saved=int((delta[keep] > 0).sum()), lost=int((delta[keep] < 0).sum()))


def test_seed(row, *, chosen):
    seed = int(row["seed"])
    metrics, first, probes, delays = {}, [], [], []
    for world, trials in TRIALS.items():
        results, counts = evaluate(row, world, trials, first, chosen)
        for arm, values in results.items():
            metrics[seed, world, arm] = values
        for arm, group in zip(ARMS[:len(GATES)+2], counts, strict=True):
            delays.append(dict(seed=seed, world=world, arm=arm, no_meal=int(group[0]),
                               **{f"lag{k}": int(group[k]) for k in range(1, 6)}))
        if world in PRIMARY:
            probes.extend(probe(row, world))
    return metrics, first, probes, delays


def test(folder, workers):
    chosen = read_choice(folder)
    rows = load(folder, False)
    scores, first, probes, delays = {}, [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (metrics, pairs, checks, times) in enumerate(
                pool.map(partial(test_seed, chosen=chosen), rows), 1):
            scores.update(metrics)
            first.extend(pairs)
            probes.extend(checks)
            delays.extend(times)
            if i % 16 == 0:
                print(f"Tested {i}/{len(rows)} policy sets", flush=True)
    save(folder/"scores.csv", [dict(seed=s, world=w, arm=a, **v) for (s, w, a), v in scores.items()])
    save(folder/"first.csv", first)
    save(folder/"probes.csv", probes)
    save(folder/"delays.csv", delays)
    planned = [(chosen, a) for a in REFERENCES]
    extra = [(chosen, a) for a in ARMS if a != chosen and a not in REFERENCES]
    extra.extend((a, "simple_veto") for a in GRID if a != chosen)
    extra.extend((("simple_veto", "split"), ("simple_veto", "neither")))
    prior.summarize(folder, scores, seeds=TEST_THRESHOLD, arms=ARMS, planned=planned,
                    extra=extra, bootstrap_seed=19931)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("validation", "test", "all"), default="all")
    args = parser.parse_args()
    if args.stage != "test":
        validate(FOLDER, args.workers)
    if args.stage != "validation":
        test(FOLDER, args.workers)

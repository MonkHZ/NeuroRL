"""Match route policies by validation survival, then measure held-out strategy variety."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from .. import RESULTS
from . import history as h
from .confidence import Belief, Model, decode
from .history_train import SETTINGS, Evidence, advice, environment, observe_features
from .match_config import MATCH_TEST, MATCH_VALID
from .routes import RIDGE, successful
from .routes_train import A
from .study import save
from .trust_train import transition
from .world import HORIZON, KILLED, N, STARTS, STARVED

FOLDER = RESULTS/"history-match"
PENALTY = dict(history=512, context=512, confidence=32)
GRID = (-100, -75, -50, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50, 75, 100)
VALIDATION = (("history", 0, 0),) + tuple(
    (name, model, bp) for model, name in enumerate(("context", "confidence"), 1) for bp in GRID)
MARGIN = .0003
PAIRS = tuple(f"{src}_to_{dst}" for src, other in (("ridge", "woods"), ("woods", "ridge"))
              for dst in ("gather", "hunt", "shelter", other))


def read(folder, name):
    with (folder/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def load(folder, validation):
    name, seeds = ("validation", MATCH_VALID) if validation else ("policies", MATCH_TEST)
    rows = read(folder, name)
    if [int(r["seed"]) for r in rows] != list(seeds):
        raise ValueError(f"Unexpected {name} seeds")
    return rows


def simulate(row, mode, trials, design, stage, rates=None):
    """Use the same start and event streams across arms, including after divergence."""
    if trials < 2 or trials % 2 or stage not in ("validation", "calibration", "test"):
        raise ValueError("Invalid trial balance or stage")
    seed, n = int(row["seed"]), len(STARTS)*trials
    names, models, cuts = zip(*design)
    threshold = np.array(cuts)/10000
    coeff = h.weights(row, PENALTY)[list(models)]
    if "random" in names:
        random_arm = names.index("random")
        rng = np.random.default_rng(seed+12_000_000+10_000*SETTINGS.index(mode))
        if np.shape(rates) != (8,) or not np.all((rates >= 0) & (rates <= 1)):
            raise ValueError("Missing or invalid calibration rates")
    table = decode(row)
    offset = 9_000_000 if stage == "calibration" else 0
    good, favored, draws, _ = environment(seed+offset, n, mode)
    shape = len(names), n
    state = np.broadcast_to(np.repeat(STARTS, trials).astype(np.int16), shape)
    z = np.zeros(shape, dtype=np.int16)
    memory, signals = Belief(Model.read(row), shape), Evidence(shape)
    tallies = np.zeros((2, len(names), 8), dtype=np.int64)
    counts = None
    if stage == "test":
        counts = np.zeros((2, *shape, A), dtype=np.int16)
        rr, cc = np.indices(shape)
    for t in range(HORIZON):
        p = np.where(state < N, state, 0)
        forecast = memory.forecast()
        kept, base, suggested = advice(table, p, z, forecast, signals.count)
        i, j = np.nonzero(base != suggested)
        idx = observe_features(t, p, kept, base, suggested, forecast, memory, signals, (i, j))
        take = h.gains(coeff, i, idx) > threshold[i]
        if stage != "validation":
            pair = idx[:, 0]-1  # First feature is the ordered pair, after the intercept.
            if "random" in names:
                mask = i == random_arm
                take[mask] = rng.random(n)[j[mask]] < rates[pair[mask]]
            keys = 8*i+pair
            for dest, events in zip(tallies, (keys, keys[take])):
                dest += np.bincount(events, minlength=dest.size).reshape(dest.shape)
        act = base.copy()
        act[i[take], j[take]] = suggested[i[take], j[take]]
        if counts is not None:
            counts[t//(HORIZON//2), rr, cc, act] += 1
        cross = (p % 2 == 1) & (act >= RIDGE)
        state, z, cleared = transition(state, p, kept, act, memory, favored[t], good[t], draws[t])
        signals.observe(cross & (state < N), act, cleared)
    return state, counts, tallies


def validation_seed(row):
    records = []
    for mode in SETTINGS:
        state, _, _ = simulate(row, mode, 128, VALIDATION, "validation")
        for (name, _, bp), lives in zip(VALIDATION, state):
            records.append(dict(seed=int(row["seed"]), world=mode, model=name, threshold_bp=bp,
                                survivors=int((lives < N).sum()), lives=len(lives)))
    return records


def nearest(totals, target, opposite=None):
    """Tie-break on cutoff magnitude, then prefer the higher signed cutoff."""
    candidates = [bp for bp in totals if opposite is None or
                  (bp*opposite < 0 if opposite else bp != 0)]
    return min(candidates, key=lambda bp: (abs(totals[bp]-target), abs(bp), -bp))


def select(records):
    totals = {name: {} for name in PENALTY}
    seen = set()
    n = 128*len(STARTS)
    for r in records:
        name, bp = r["model"], int(r["threshold_bp"])
        key = int(r["seed"]), r["world"], name, bp
        count = int(r["survivors"])
        if key in seen or int(r["lives"]) != n or not 0 <= count <= n:
            raise ValueError("Invalid validation trial")
        seen.add(key)
        totals[name][bp] = totals[name].get(bp, 0)+count
    if seen != {(s, w, m, bp) for s in MATCH_VALID for w in SETTINGS for m, _, bp in VALIDATION}:
        raise ValueError("Incomplete validation grid")
    lives = n*len(MATCH_VALID)*len(SETTINGS)
    target = totals["history"][0]
    choice = {name: nearest(v, target) for name, v in totals.items()}
    choice["opposite"] = nearest(totals["context"], target, choice["context"])
    curve = []
    for name, _, bp in VALIDATION:
        count = totals[name][bp]
        curve.append(dict(model=name, threshold_bp=bp, survivors=count, lives=lives,
                          survival=count/lives, gap=(count-target)/lives, selected=choice[name] == bp,
                          opposite=name == "context" and bp == choice["opposite"]))
    return choice, curve


def validate(folder, workers):
    rows = load(folder, True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scores = [item for group in pool.map(validation_seed, rows) for item in group]
    choice, curve = select(scores)
    save(folder/"validation_scores.csv", scores)
    save(folder/"selection.csv", curve)
    print("Validation cutoffs in basis points", choice, flush=True)


def locked(folder):
    choice, curve = select(read(folder, "validation_scores"))
    expected = [{k: str(round(v, 10) if isinstance(v, float) else v) for k, v in r.items()}
                for r in curve]
    if read(folder, "selection") != expected:
        raise ValueError("Selection differs from the survival-only rule")
    return choice


def arms(choice):
    return (("history", 0, 0), ("context", 1, choice["context"]),
            ("opposite", 1, choice["opposite"]), ("context_zero", 1, 0),
            ("confidence", 2, choice["confidence"]), ("confidence_zero", 2, 0),
            ("random", 0, 0), ("always", 0, -np.inf), ("ignore", 0, np.inf))


def calibrate(tallies):
    offers, yes = tallies
    fallback = yes.sum()/offers.sum() if offers.sum() else 0.
    return np.divide(yes, offers, out=np.full(8, fallback), where=offers > 0)


def test_seed(row, *, choice, trials=256, repeat=False):
    seed = int(row["seed"])
    design = arms(choice)[:4] if repeat else arms(choice)
    names = [a for a, _, _ in design]
    rates = None
    if not repeat:
        calibration = sum(simulate(row, w, 64, design[:1], "calibration")[2][:, 0] for w in SETTINGS)
        rates = calibrate(calibration)
    totals = np.zeros((2, len(names), 8), np.int64)
    scores, common, checks = [], [], []
    for w in SETTINGS:
        state, counts, events = simulate(row, w, trials, design, "test", rates)
        totals += events
        both = (state[0] < N) & (state[1] < N)
        for i, name in enumerate(names):
            live = state[i] < N
            offered, followed = map(int, events[:, i].sum(axis=1))
            scores.append(dict(seed=seed, world=w, arm=name, lives=len(live), survivors=int(live.sum()),
                               survival=float(live.mean()), injury=float((state[i] == KILLED).mean()),
                               starvation=float((state[i] == STARVED).mean()), offers=offered,
                               followed=followed, trust=followed/offered if offered else 0.,
                               **successful(counts[:, i], live, trials)))
            if i < 2:
                common.append(dict(seed=seed, world=w, arm=name, lives=len(live),
                                   shared=int(both.sum()), exclusive=int((live & ~both).sum()),
                                   **successful(counts[:, i], both, trials)))
    if repeat:
        return scores, common, checks
    for j, label in enumerate(PAIRS):
        rec = dict(seed=seed, proposal=label, offers=int(calibration[0, j]),
                   followed=int(calibration[1, j]), target=float(rates[j]))
        for name in ("history", "random"):
            a, b = map(int, totals[:, names.index(name), j])
            rec.update({name+"_offers": a, name+"_followed": b, name+"_rate": b/a if a else ""})
        checks.append(rec)
    return scores, common, checks


def decision(low, high, variety_low, stable_low):
    matched = low > -MARGIN and high < MARGIN
    return dict(matched=matched, more_variety=matched and variety_low > 0,
                more_persistent=matched and stable_low > 0)


def summarize(folder, scores, common, seeds=MATCH_TEST, bootstrap_seed=21931):
    n = len(seeds)
    draws = np.random.default_rng(bootstrap_seed).integers(n, size=(12000, n))
    boot = np.array([np.bincount(x, minlength=n) for x in draws], dtype=float)/n
    means, contrasts, decisions = [], [], []
    for cohort, records in (("all", scores), ("shared", common)):
        names = list(dict.fromkeys(r["arm"] for r in records))
        fields = [k for k in records[0] if k not in ("seed", "world", "arm")]
        data = {(r["seed"], r["world"], r["arm"]): [float(r[k]) for k in fields]
                for r in records}
        if len(data) != len(records) or len(data) != n*len(names)*len(SETTINGS):
            raise ValueError("Incomplete or duplicated replay")
        for group, worlds in h.GROUPS.items():
            sample = {}
            for name in names:
                values = np.array([[data[s, w, name] for w in worlds] for s in seeds])
                sample[name] = values.mean(axis=1)
                means.extend(dict(cohort=cohort, group=group, arm=name, metric=k, mean=float(x))
                             for k, x in zip(fields, sample[name].mean(axis=0)))
            for name in names[1:]:
                diff = sample["history"]-sample[name]
                low, high = np.quantile(boot @ diff, [.025, .975], axis=0)
                intervals = {}
                for k, x, lo, hi in zip(fields, diff.mean(axis=0), low, high):
                    intervals[k] = float(lo), float(hi)
                    contrasts.append(dict(cohort=cohort, group=group, comparator=name, metric=k,
                                          difference=float(x), low=float(lo), high=float(hi)))
                if cohort == "all":
                    flags = decision(*intervals["survival"], intervals["diversity"][0],
                                     intervals["stable"][0])
                    decisions.append(dict(group=group, comparator=name,
                                          primary=group == "primary" and name == "context", **flags))
    save(folder/"summary.csv", means)
    save(folder/"contrasts.csv", contrasts)
    save(folder/"decisions.csv", decisions)


def test(folder, workers, repeat=False):
    choice = locked(folder)
    if repeat:
        from .match_repeat_train import REPEAT_TEST
        if choice != dict(history=0, context=40, opposite=-40, confidence=30):
            raise ValueError("Replication requires the published selection")
        folder = folder/"repeat"
        seeds, bootstrap_seed = REPEAT_TEST, 22931
        rows = read(folder, "policies")
        if [int(r["seed"]) for r in rows] != list(seeds):
            raise ValueError("Unexpected replication seeds")
    else:
        seeds, bootstrap_seed = MATCH_TEST, 21931
        rows = load(folder, False)
    scores, common, rates = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        run = partial(test_seed, choice=choice, repeat=repeat)
        for i, (a, b, c) in enumerate(pool.map(run, rows), 1):
            scores.extend(a)
            common.extend(b)
            rates.extend(c)
            if i % 32 == 0:
                print("Tested", i, "of", len(rows), flush=True)
    for key, records in (("scores", scores), ("common", common), ("rates", rates)):
        if records:
            save(folder/(key+".csv"), records)
    summarize(folder, scores, common, seeds, bootstrap_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "test", "repeat", "all"), default="all")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage in ("all", "validation"):
        validate(FOLDER, args.workers)
    if args.stage in ("all", "test"):
        test(FOLDER, args.workers)
    if args.stage in ("all", "repeat"):
        test(FOLDER, args.workers, repeat=True)

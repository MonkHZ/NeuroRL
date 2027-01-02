"""Choose route-history regularization on validation fits, then evaluate new policies."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from .. import RESULTS
from .confidence import Belief, Model, decode
from .history_train import (DIMS, HISTORY_TEST, HISTORY_VALID, MODELS, PENALTIES, SETTINGS,
                            Evidence, advice, environment, observe_features, training_pairs)
from .routes import RIDGE, lookup, successful
from .routes_train import A
from .study import save
from .trust import MARGINS
from .trust_train import transition
from .world import HORIZON, KILLED, N, STARTS, STARVED

FOLDER = RESULTS / "history"
ARMS = ("history", "context", "confidence", "always", "ignore", "latest", "fixed", "survival")
PLAN = ("always", "ignore", "context")
GROUPS = {"primary": SETTINGS, "steady": SETTINGS[:4], "changing": SETTINGS[4:],
          **{w: (w,) for w in SETTINGS}}
VALID_ARMS = tuple(f"{m}_{p}" for m in MODELS for p in PENALTIES)


def load(folder, validation):
    name, expected = (("validation.csv", HISTORY_VALID) if validation else
                      ("policies.csv", HISTORY_TEST))
    with (folder/name).open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["seed"]) for r in rows] != list(expected):
        raise ValueError(f"Incorrect {name} seeds")
    return rows


def weights(row, selected):
    values = np.array(row["history_coeff"].split(), float).reshape(len(MODELS), len(PENALTIES), -1)
    if values.shape[-1] != DIMS[-1] or not np.isfinite(values).all():
        raise ValueError("Invalid coefficients")
    for i, width in enumerate(DIMS):
        if values[i, :, width:].any():
            raise ValueError("Coefficient outside allowed inputs")
    if selected is None:
        return values.reshape(len(VALID_ARMS), -1)
    return np.stack([values[MODELS.index(name), PENALTIES.index(selected[name])]
                     for name in ARMS[:3]])


def gains(coeff, i, idx):
    return coeff[i, 0]+coeff[i[:, None], idx].sum(axis=1)


def evaluate(row, mode, selected, trials):
    if trials < 2 or trials % 2:
        raise ValueError("Balance the initial route")
    validating = selected is None
    arms = VALID_ARMS if validating else ARMS
    coeff = weights(row, selected)
    n = len(STARTS)*trials
    table, p_food = decode(row), lookup()[0][0]
    good, favored, draws, _ = environment(int(row["seed"]), n, mode)
    shape = (len(arms), n)
    state = np.broadcast_to(np.repeat(STARTS, trials).astype(np.int16), shape)
    z = np.zeros(shape, dtype=np.int16)
    memory, signals = Belief(Model.read(row), shape), Evidence(shape)
    counts = np.zeros((2, *shape, A), dtype=np.int16)
    visits = np.zeros((7, len(arms)), dtype=np.int64)
    rr, cc = np.indices(shape)
    for t in range(HORIZON):
        live = state < N
        p = np.where(live, state, 0)
        forecast = memory.forecast()
        kept, base, suggested = advice(table, p, z, forecast, signals.count)
        disputed = base != suggested
        i, j = np.nonzero(disputed[:len(coeff)])
        idx = observe_features(t, p, kept, base, suggested, forecast, memory, signals, (i, j))
        take = gains(coeff, i, idx) > 0
        act = base.copy()
        act[i, j] = np.where(take, suggested[i, j], base[i, j])
        if not validating:
            act[3] = suggested[3]
            # The latest nonfatal crossing sign names one route. Never initiate a new escape.
            eligible = (p[5] % 2 == 1) & (base[5] >= RIDGE) & (signals.count[5] > 0)
            act[5] = np.where(eligible, np.where(signals.last[5] == 1, RIDGE, RIDGE+1), base[5])
            act[6] = table["fixed"][p[6]]
            act[7] = table["survival"][p[7]]
        counts[t//(HORIZON//2), rr, cc, act] += 1
        cross = (p % 2 == 1) & (act >= RIDGE)
        accepted = disputed & (act == suggested)
        state, z, cleared = transition(state, p, kept, act, memory, favored[t], good[t], draws[t])
        signals.observe(cross & (state < N), act, cleared)
        meal = (state < N) & (act < 2) & (draws[t, 0] < p_food[p*A+act])
        for k, event in enumerate((cross, cross & ((act == RIDGE) == favored[t]), meal,
                                   live & (act < 2), disputed, accepted, accepted & (act < RIDGE))):
            visits[k] += event.sum(axis=1)
    metrics = {}
    for i, arm in enumerate(arms):
        alive = state[i] < N
        crosses, correct, meals, attempts, disputes, accepted, cancelled = map(int, visits[:, i])
        scores = dict(survival=float(alive.mean()), starvation=float((state[i] == STARVED).mean()),
                      injury=float((state[i] == KILLED).mean()), crossings=crosses/n,
                      correct=correct/crosses if crosses else 0., meals=meals/n, feeding=attempts/n,
                      **successful(counts[:, i], alive, trials))
        if validating or arm in ARMS[:5]:
            scores.update(disputes=disputes/n, accepted=accepted/n, cancelled=cancelled/n,
                          trust=accepted/disputes if disputes else 0.)
        metrics[arm] = scores
    return metrics


def validate_seed(row):
    for_world = []
    for mode in SETTINGS:
        for arm, scores in evaluate(row, mode, None, 128).items():
            for_world.append(dict(seed=int(row["seed"]), world=mode, arm=arm, **scores))
    return for_world


def select(means):
    return {m: max(PENALTIES, key=lambda p: (means[f"{m}_{p}"], p)) for m in MODELS}


def validate(folder, workers):
    rows = load(folder, True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scores = [r for group in pool.map(validate_seed, rows) for r in group]
    save(folder/"validation_scores.csv", scores)
    means = {a: float(np.mean([r["survival"] for r in scores if r["arm"] == a])) for a in VALID_ARMS}
    selected = select(means)
    save(folder/"selection.csv", [dict(model=m, penalty=p, survival=means[f"{m}_{p}"],
                                      selected=p == selected[m]) for m in MODELS for p in PENALTIES])
    print("Validation choices", selected, flush=True)


def read_choice(folder):
    with (folder/"selection.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    means = {r["model"]+"_"+r["penalty"]: float(r["survival"]) for r in rows}
    chosen = select(means)
    if [r["model"]+"_"+r["penalty"] for r in rows if r["selected"] == "True"] != [
            f"{m}_{chosen[m]}" for m in MODELS]:
        raise ValueError("Unexpected penalty selection")
    return chosen


def probes(row, mode, chosen, trials=64):
    """Compare learners on identical base-policy histories, with fresh paired continuations."""
    seed = int(row["seed"])
    world = environment(seed, len(STARTS)*trials, mode, probe=True)
    idx, outcome, turn, boundary, action = training_pairs(row, world)
    coeff = weights(row, chosen)
    scores = np.stack([w[0]+w[idx].sum(axis=1) for w in coeff])
    accepted = scores > 0
    windows = (("steady", turn < HORIZON),) if mode.startswith("steady") else (
        ("before", turn < boundary), ("first10", (turn >= boundary) & (turn < boundary+10)),
        ("later", turn >= boundary+10))
    for phase, mask in windows:
        for type_, move in (("cancel", action < RIDGE), ("reroute", action >= RIDGE)):
            for take in (False, True):
                keep = mask & move & (accepted[0] == take)
                if not keep.any():
                    continue
                yield dict(seed=seed, world=mode, phase=phase, proposal=type_, followed=int(take),
                           offers=int(keep.sum()), context_yes=int(accepted[1, keep].sum()),
                           confidence_yes=int(accepted[2, keep].sum()),
                           predicted_sum=round(float(scores[0, keep].sum()), 8),
                           saved=int((outcome[keep] > 0).sum()), lost=int((outcome[keep] < 0).sum()))


def test_seed(row, *, chosen):
    scores, checks = {}, []
    for mode in SETTINGS:
        for arm, metrics in evaluate(row, mode, chosen, 256).items():
            scores[int(row["seed"]), mode, arm] = metrics
        checks.extend(probes(row, mode, chosen))
    return scores, checks


def summarize(folder, scores):
    n = len(HISTORY_TEST)
    draws = np.random.default_rng(20931).integers(n, size=(12000, n))
    boot = np.array([np.bincount(x, minlength=n) for x in draws], dtype=float)/n
    q = .05/(2*len(PLAN))
    means, contrasts, decisions = [], [], []
    fields = list(scores[HISTORY_TEST.start, SETTINGS[0], "history"])
    for name, worlds in GROUPS.items():
        sample = {}
        for arm in ARMS:
            keys = list(scores[HISTORY_TEST.start, SETTINGS[0], arm])
            v = np.array([[[scores[s, w, arm][k] for k in keys] for w in worlds]
                          for s in HISTORY_TEST]).mean(axis=1)
            sample[arm] = dict(zip(keys, v.T, strict=True))
            means.append(dict(world=name, arm=arm,
                              **{k: float(sample[arm][k].mean()) if k in keys else "" for k in fields}))
        for a, b in ([("history", ref) for ref in ARMS[1:]]+
                     [("always", "ignore"), ("context", "ignore"), ("context", "always")]):
            keys = list(sample[b])
            d = np.stack([sample[a][k]-sample[b][k] for k in keys], axis=1)
            low, high = np.quantile(boot@d, [q, 1-q], axis=0)
            for k, value, lo, hi in zip(keys, d.mean(axis=0), low, high, strict=True):
                contrasts.append(dict(world=name, first=a, other=b, metric=k,
                                      difference=float(value), low=float(lo), high=float(hi)))
            if name == "primary" and a == "history" and b in PLAN:
                checks = {k: bool(low[keys.index(k)] > cut) for k, cut in MARGINS.items()}
                decisions.append(dict(first=a, other=b, **checks, passed=all(checks.values())))
    save(folder/"summary.csv", means)
    save(folder/"contrasts.csv", contrasts)
    save(folder/"decisions.csv", decisions)


def test(folder, workers):
    chosen = read_choice(folder)
    rows = load(folder, False)
    scores, probes_out = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (metrics, checks) in enumerate(pool.map(partial(test_seed, chosen=chosen), rows), 1):
            scores.update(metrics)
            probes_out.extend(checks)
            if i % 16 == 0:
                print(f"Scored {i}/{len(rows)} held-out fits", flush=True)
    save(folder/"scores.csv", [dict(seed=s, world=w, arm=a, **v) for (s, w, a), v in scores.items()])
    save(folder/"probes.csv", probes_out)
    summarize(folder, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("validation", "test", "all"), default="all")
    args = parser.parse_args()
    if args.stage != "test":
        validate(FOLDER, args.workers)
    if args.stage != "validation":
        test(FOLDER, args.workers)

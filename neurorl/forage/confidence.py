"""Replay Colab policies without fitting. Compare decisions on paired hidden environments."""

import csv
from dataclasses import dataclass

import numpy as np

from .. import RESULTS
from .confidence_train import TEST_SEEDS
from .routes import RIDGE, WOODS, lookup, successful
from .routes_train import A, SIZE
from .study import save
from .world import HORIZON, KILLED, N, STARTS, STARVED

FOLDER = RESULTS / "confidence"
PRIMARY = ("switch", "noisy")
TRIALS = dict(switch=512, noisy=512, stable=256, frequent=256)
RELIABILITY = dict(switch=.94, noisy=.75, stable=.75, frequent=.94)
ARMS = ("neither", "legacy_joint", "legacy_split", "fixed", "survival",
        "short_joint", "short_split", "vote_joint", "vote_split", "long_joint", "long_split")
FORECAST = slice(5, None)
CONFIRM = ("long_joint", "short_split", "neither")
DIAGNOSTICS = ("last", "pair", "long")


@dataclass(frozen=True)
class Model:
    hazard: float
    low: float
    high: float
    fraction: float

    @classmethod
    def read(cls, row):
        result = cls(*(float(row[k]) for k in ("hazard", "low", "high", "high_fraction")))
        if not (0 < result.hazard < .5 and .5 < result.low <= result.high < 1
                and 0 < result.fraction < 1):
            raise ValueError("Invalid filter parameters")
        return result

    @property
    def decay(self):
        return 1-2*self.hazard

    @property
    def strength(self):
        # Marginalize the shared reliability of the observation and future attempt.
        return .5*((1-self.fraction)*(2*self.low-1)**2+self.fraction*(2*self.high-1)**2)

    def pair_failure(self, gap):
        """Probability of an unfavorable ridge given just a success then a failure."""
        bad = total = 0.
        for rate, weight in ((self.low, 1-self.fraction), (self.high, self.fraction)):
            good = .5+(rate-.5)*self.decay**gap
            bad += weight*(1-good)*rate
            total += weight*((1-good)*rate+good*(1-rate))
        return bad/total


class Belief:
    """One column per path. Only elapsed turns and nonfatal observations enter."""

    def __init__(self, model, shape):
        self.m = model
        f = model.fraction
        self.mass = tuple(np.full(shape, x/2) for x in (1-f, 1-f, f, f))

    def forecast(self):
        a, b, c, d = self.mass
        return a*self.m.low+b*(1-self.m.low)+c*self.m.high+d*(1-self.m.high)

    def update(self, seen, ridge):
        """Condition on this turn, return posterior P(woods), transition to next turn."""
        a, b, c, d = self.mass
        x = np.where(ridge, self.m.low, 1-self.m.low)
        y = np.where(ridge, self.m.high, 1-self.m.high)
        a, b = a*np.where(seen, x, 1.), b*np.where(seen, 1-x, 1.)
        c, d = c*np.where(seen, y, 1.), d*np.where(seen, 1-y, 1.)
        scale = 1/(a+b+c+d)
        h = self.m.hazard
        self.mass = (((1-h)*a+h*b)*scale, ((1-h)*b+h*a)*scale,
                     ((1-h)*c+h*d)*scale, ((1-h)*d+h*c)*scale)
        return (b+d)*scale


def decode(row):
    tables = {}
    for name in ("gate", "aware_gate", "base", "aware", "stay", "fixed", "survival"):
        length = {"aware": 3*SIZE, "fixed": N, "survival": N}.get(name, SIZE)
        gate = name.endswith("gate")
        digits = "01" if gate else "012" if name == "stay" else "01234"
        if len(row[name]) != length or not set(row[name]) <= set(digits):
            raise ValueError(f"Invalid {name} table")
        table = np.array(list(row[name]), dtype=np.int16)
        if gate and table[:N].any():
            raise ValueError("Unexpected reset at zero stress")
        tables[name] = table.astype(bool) if gate else table
    for name in ("advantages", "slopes"):
        arr = np.array(row[name].split(), dtype=float).reshape(SIZE, 2)
        if not np.isfinite(arr).all():
            raise ValueError(f"Invalid {name}")
        tables[name] = arr
    return tables


def schedule(seed, mode, n, probes=False):
    if mode not in TRIALS or n % 2:
        raise ValueError("Invalid scenario")
    # Shared draws across agents, independent streams across experimental settings.
    rng = np.random.default_rng(seed+800000+10000*list(TRIALS).index(mode)+100000*probes)
    windows = ((14, 23), (35, 46))
    if mode == "frequent":
        windows = ((9, 13), (21, 25), (33, 37), (45, 49))
    if mode == "stable":
        windows = ()
    flips = np.zeros((HORIZON+1, n), dtype=bool)
    for lo, hi in windows:
        flips[rng.integers(lo, hi+1, n), np.arange(n)] = True
    return flips, rng


def decide(tables, physical, z, near, cue, forecast):
    """The two legacy agents use their latest cue. New arms alternate joint and split."""
    incoming = physical + z*N
    reset = tables["gate"][incoming]
    reset[1] = tables["aware_gate"][incoming[1]]
    reset[3:5] = False
    index = incoming - reset*(z*N)
    a = tables["base"][index]
    suggestion = tables["aware"][index[1:3]+cue*SIZE]
    a[1] = suggestion[0]
    a[2] = np.where(near[2] & (a[2] >= RIDGE) & (suggestion[1] >= RIDGE),
                    suggestion[1], a[2])
    a[3], a[4] = tables["fixed"][physical[3]], tables["survival"][physical[4]]
    # Only threat-state decisions can change. No forecast means exactly the pooled act.
    sub = a[FORECAST]
    rows, cols = np.nonzero(near[FORECAST] & (forecast != .5))
    key = index[FORECAST][rows, cols]
    gap = forecast[rows, cols]-.5
    adv, slope = tables["advantages"], tables["slopes"]
    ridge = adv[key, 0]+gap*slope[key, 0]
    woods = adv[key, 1]-gap*slope[key, 1]
    where = np.where(ridge >= woods, RIDGE, WOODS)
    joint = np.where(np.maximum(ridge, woods) > 0, where, tables["stay"][key])
    original = sub[rows, cols]
    split = np.where(original >= RIDGE, where, original)
    sub[rows, cols] = np.where(rows % 2, split, joint)
    return a, reset


def evaluate(row, mode, trials):
    tables, model = decode(row), Model.read(row)
    p, dest, loads = lookup()
    n = len(STARTS)*trials
    if trials % 2:
        raise ValueError("Need balanced starting routes")
    flips, rng = schedule(int(row["seed"]), mode, n)
    favored = np.tile(np.repeat([True, False], trials//2), len(STARTS))
    shape = (len(ARMS), n)
    physical0 = np.repeat(STARTS, trials).astype(np.int16)
    state = np.broadcast_to(physical0, shape)
    z = np.zeros_like(state)
    cue = np.zeros((2, n), dtype=np.int16)
    history = np.empty((HORIZON, *shape), dtype=np.int8)
    counts = np.zeros((6, len(ARMS)), dtype=np.int64)
    error = np.zeros(6)
    pred = np.full((6, n), .5)
    votes = np.zeros((3, 2, n), dtype=np.int8)
    memory = Belief(model, (2, n))
    good = RELIABILITY[mode]
    for t in range(1, HORIZON+1):
        favored ^= flips[t]
        live = state < N
        near = live & (state % 2 == 1)
        physical = np.where(live, state, 0)
        a, reset = decide(tables, physical, z, near, cue, pred)
        history[t-1] = a
        cross = near & (a >= RIDGE)
        right = (a == RIDGE) == favored
        r = physical*A+a
        u = rng.random((4, n))
        stay = np.where(cross, np.where(right, 1-good, good), p[2, r])
        threat = u[2] < stay
        hurt = u[1] < p[1, r]
        j = 8*(u[0] < p[0, r]) + 4*hurt + 2*threat + (u[3] < p[3, r])
        state = np.where(live, dest[r, j], state)
        z = loads[np.where(reset, 0, z), r, j]
        valid = cross & (state < N)
        for i, event in enumerate((live, live & reset, near, cross, cross & right, valid)):
            counts[i] += event.sum(axis=1)

        # Both a clear ridge and failed woods support ridge. Squared error is
        # unchanged if both the probability and the binary outcome are inverted.
        ridge = (a == RIDGE) ^ threat
        cue = np.where(valid[1:3], 2-ridge[1:3].astype(np.int16), cue)
        seen, positive = valid[FORECAST], ridge[FORECAST]
        error += ((pred-positive)**2*seen).sum(axis=1)
        sign = np.where(positive, 1, -1).astype(np.int8)
        votes[1:] = np.where(seen[2:4], votes[:-1], votes[1:])
        votes[0] = np.where(seen[2:4], sign[2:4], votes[0])
        vote = votes.sum(axis=0)/np.maximum(1, np.count_nonzero(votes, axis=0))
        pred[:4] = .5+model.decay*np.where(
            seen[:4], model.strength*np.vstack((sign[:2], vote)), pred[:4]-.5)
        memory.update(seen[4:], positive[4:])
        pred[4:] = memory.forecast()

    halves = history.reshape(2, HORIZON//2, *shape)
    acts = np.stack([(halves == a).sum(axis=1, dtype=np.int16) for a in range(A)], axis=-1)
    result = {}
    for i, name in enumerate(ARMS):
        alive = state[i] < N
        total, resets, near, attempts, correct, observed = map(int, counts[:, i])
        score = dict(survival=float(alive.mean()), starvation=float((state[i] == STARVED).mean()),
                     injury=float((state[i] == KILLED).mean()), resets=resets/total,
                     crossings=attempts/n, escape_attempt=attempts/near, correct=correct/attempts,
                     **successful(acts[:, i], alive, trials))
        if i >= FORECAST.start:
            score["brier"] = float(error[i-FORECAST.start]/observed)
        result[name] = score
    return result


def classification(y, prob):
    """Midrank AUC with floating-point ties grouped at 12 decimals."""
    pos, neg = np.round(prob[y], 12), np.sort(np.round(prob[~y], 12))
    rank = np.searchsorted(neg, pos, "left")+np.searchsorted(neg, pos, "right")
    if not len(pos) or not len(neg):
        raise ValueError("Need both kinds of failures")
    return dict(brier=float(np.mean((prob-y)**2)), auc=float(rank.mean()/(2*len(neg))),
                false_alarm=float((neg > .5).mean()), missed=float((pos <= .5).mean()))


def diagnose(row, mode, n=2048, gap_rows=None):
    model = Model.read(row)
    flips, rng = schedule(int(row["seed"]), mode, n, probes=True)
    favored = np.repeat([True, False], n//2)
    memory = Belief(model, (n,))
    previous = np.zeros(n, dtype=bool)
    gap = np.zeros(n, dtype=int)
    events = []
    for t in range(1, HORIZON+1):
        favored ^= flips[t]
        seen = rng.random(n) < .2
        success = (rng.random(n) < RELIABILITY[mode]) == favored
        prob = memory.update(seen, success)
        gap += 1
        # Selection is for scoring only. The filter never sees the true label.
        use = seen & ~success & previous
        events.append((~favored[use], gap[use], prob[use]))
        previous = np.where(seen, success & favored, previous)
        gap[seen] = 0
    y, elapsed, full = (np.concatenate(values) for values in zip(*events, strict=True))
    last = model.low*(1-model.fraction)+model.high*model.fraction
    estimates = (np.full(len(y), last), model.pair_failure(elapsed), full)
    if gap_rows is not None:
        # Exploratory calibration by gap among the same selected failures.
        for lo, hi in ((1, 2), (3, 5), (6, 10), (11, HORIZON)):
            group = (elapsed >= lo) & (elapsed <= hi)
            gap_rows.append(dict(seed=int(row["seed"]), world=mode, minimum=lo, maximum=hi,
                                 failures=int(group.sum()), changed=int(y[group].sum()),
                                 pair_sum=float(estimates[1][group].sum()),
                                 long_sum=float(full[group].sum())))
    return {name: dict(changed=int(y.sum()), unlucky=int((~y).sum()), **classification(y, pred))
            for name, pred in zip(DIAGNOSTICS, estimates, strict=True)}


def summarize(folder, records, diagnostic=False):
    arms = DIAGNOSTICS if diagnostic else ARMS
    worlds = PRIMARY if diagnostic else tuple(TRIALS)
    pairs = ([("long", "last"), ("long", "pair")] if diagnostic else
             [("long_split", other) for other in (*CONFIRM, "vote_split", "legacy_joint",
                                                  "legacy_split", "fixed", "survival")] +
             [("long_joint", other) for other in ("short_joint", "vote_joint", "neither")] +
             [("short_split", "short_joint"), ("vote_split", "vote_joint"),
             ("legacy_split", "legacy_joint"), ("legacy_split", "neither")])
    draws = np.random.default_rng(16931).integers(len(TEST_SEEDS), size=(6000, len(TEST_SEEDS)))
    weights = np.array([np.bincount(sample, minlength=len(TEST_SEEDS)) for sample in draws],
                       dtype=float)/len(TEST_SEEDS)
    summaries, intervals = [], []
    fields = list(records[TEST_SEEDS.start, worlds[0], arms[-1]])
    for world in ("primary", *worlds):
        selected = PRIMARY if world == "primary" else [world]
        by_arm = {}
        for name in arms:
            sample = records[TEST_SEEDS.start, worlds[0], name]
            vals = {}
            for key in fields:
                if key not in sample:
                    continue
                vals[key] = np.mean([[records[seed, w, name][key] for w in selected]
                                     for seed in TEST_SEEDS], axis=1)
            by_arm[name] = vals
            summaries.append(dict(world=world, arm=name,
                                  **{k: float(vals[k].mean()) if k in vals else ""
                                     for k in fields}))
        for first, other in pairs:
            for key, value in by_arm[first].items():
                if key not in by_arm[other] or key in ("changed", "unlucky"):
                    continue
                diff = value-by_arm[other][key]
                low, high = np.quantile(weights@diff, [.05/6, 1-.05/6])
                intervals.append(dict(world=world, first=first, other=other, metric=key,
                                      difference=float(diff.mean()), low=float(low), high=float(high)))
    prefix = "diagnostic_" if diagnostic else ""
    save(folder/(prefix+"summary.csv"), summaries)
    save(folder/(prefix+"contrasts.csv"), intervals)
    if not diagnostic:
        save(folder/"decisions.csv", list(decisions(intervals)))


def decisions(intervals):
    """Joint requirement on the three outcomes for each planned comparison."""
    margins = dict(survival=0., diversity=-.01, stable=-.005)
    limits = {(r["other"], r["metric"]): r["low"] for r in intervals
              if r["world"] == "primary" and r["first"] == "long_split"}
    for name in CONFIRM:
        checks = {k: limits[name, k] > threshold for k, threshold in margins.items()}
        yield dict(first="long_split", other=name, **checks, passed=all(checks.values()))


def replay(folder=FOLDER):
    with (folder/"policies.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [int(row["seed"]) for row in rows] != list(TEST_SEEDS):
        raise ValueError("Unexpected confidence policy seeds")
    scores, probes, gaps = {}, {}, []
    for count, row in enumerate(rows, 1):
        seed = int(row["seed"])
        for mode, trials in TRIALS.items():
            for name, metrics in evaluate(row, mode, trials).items():
                scores[seed, mode, name] = metrics
            if mode in PRIMARY:
                for name, metrics in diagnose(row, mode, gap_rows=gaps).items():
                    probes[seed, mode, name] = metrics
        if count % 12 == 0:
            print(f"Scored {count}/{len(rows)} paired seeds", flush=True)
    save(folder/"gaps.csv", gaps)
    for diagnostic, results, name in ((False, scores, "scores"), (True, probes, "diagnostic")):
        save(folder/(name+".csv"),
             [dict(seed=s, world=w, arm=a, **values,
                   **({"brier": ""} if "brier" not in values else {}))
              for (s, w, a), values in results.items()])
        summarize(folder, results, diagnostic)


if __name__ == "__main__":
    replay()

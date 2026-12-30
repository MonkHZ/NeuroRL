"""Replay the Colab policies, with no learning or account access during scoring."""

import csv
from functools import lru_cache

import numpy as np

from .. import RESULTS
from .control_train import INDEX4, SEEDS, TEST_STAY, augmented, design
from .strategies import BOOTSTRAPS, TRIALS, path_scores
from .stress import SIZE
from .study import save
from .world import HORIZON, KILLED, N, STARTS, STARVED, STATES, WORLDS

FOLDER = RESULTS / "control"
ARMS = ("informed", "blind", "stale", "memory", "fast", "meal", "zero", "survival", "fixed")
NEAR = np.array([s.near for s in STATES]*4, dtype=bool)
MEAL = np.array([s.near and s.rich and s.energy <= 4 and s.health >= 2 for s in STATES]*4,
                dtype=bool)
PHYS = INDEX4 % N


def estimate(bits, n=64):
    if len(bits) != 128 or not set(bits) <= {"0", "1"} or not 1 <= n <= 64:
        raise ValueError("Expected 64 paired binary trial outcomes")
    return (bits[:2*n:2].count("1") - bits[1:2*n:2].count("1")) / n


def decode(row):
    result = {}
    for arm in ("memory", "survival", "fixed"):
        raw = row[arm]
        if len(raw) != (SIZE if arm == "memory" else N) or not set(raw) <= set("0123"):
            raise ValueError("Invalid foraging policy")
        result[arm] = np.array(list(raw), dtype=int)
    for name in ("low", "high", "blind"):
        gain = np.array(row["gain_"+name].split(), dtype=float)
        if gain.shape != (SIZE,) or not np.isfinite(gain).all() or np.any(gain[:N]):
            raise ValueError("Invalid stress advantages")
        result[name] = gain
    a, b = float(row["anchor_low"]), float(row["anchor_high"])
    if not -1 <= a < b <= 1:
        raise ValueError("Invalid training control estimates")
    result["anchors"] = (a, b)
    for name in TEST_STAY:
        result["trials_"+name] = row["trials_"+name]
        estimate(row["trials_"+name])
    return result


def load(folder=FOLDER):
    with (folder/"policies.csv").open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    if [int(r["seed"]) for r in data] != list(SEEDS):
        raise ValueError("Training seeds missing, duplicated, or reordered")
    return {int(r["seed"]): decode(r) for r in data}


def gate(data, control):
    """Only empirical estimates enter this decision. No test parameters or labels."""
    a, b = data["anchors"]
    mix = np.clip((control - a)/(b - a), 0, 1)
    return (1-mix)*data["low"] + mix*data["high"] > 0


def policies(data, condition):
    """Map incoming state to physical action, retained state and fast-update flag."""
    other = "low" if condition == "high" else "high"
    measurements = {n: estimate(data["trials_"+condition], n) for n in (4, 16, 64)}
    measurements[0] = estimate(data["trials_"+other])
    memory = data["memory"]

    def reset(mask):
        kept = np.where(mask, PHYS, INDEX4)
        return memory[kept], kept, False

    arms = dict(informed=reset(gate(data, measurements[64])), blind=reset(data["blind"] > 0),
                stale=reset(gate(data, measurements[0])), memory=reset(False),
                fast=(memory, INDEX4, True), meal=(memory[np.where(MEAL, PHYS, INDEX4)], INDEX4, True),
                zero=reset(True), survival=(data["survival"][PHYS], INDEX4, False),
                fixed=(data["fixed"][PHYS], INDEX4, False))
    for n in (4, 16):
        arms[str(n)] = reset(gate(data, measurements[n]))
    return arms, measurements


@lru_cache(maxsize=1)
def destinations():
    """For each retained state, action and outcome, map to the next augmented state."""
    _, d, _ = design(TEST_STAY["low"])
    ordinary = np.tile(d, (4, 1)) + SIZE - N
    src, dst, j, _ = augmented()
    ordinary[src, j] = dst
    health = np.array([s.health for s in STATES])
    clear = ~NEAR[dst] & (health[dst % N] >= health[src//4 % N])
    fast = ordinary.copy()
    fast[src[clear], j[clear]] %= N
    return ordinary, fast


def kernel(policy, stay, world="standard"):
    actions, kept, fast = policy
    prob, _, _ = design(stay, world)
    return prob[PHYS*4 + actions], destinations()[int(fast)][kept*4 + actions]


def exact(policy, stay, world="standard", detail=False):
    p, target = kernel(policy, stay, world)
    a, kept, _ = policy
    src, j = np.nonzero((target < SIZE) & (p > 0))
    dst = target[src, j]
    mass = p[src, j]
    x = np.zeros(SIZE)
    x[list(STARTS)] = 1/len(STARTS)
    visits = np.zeros(SIZE)
    if detail:
        # A quiet spell after danger ends at the first food attempt or renewed danger.
        quiet = ~NEAR[dst]
        qsrc, qdst, qm = src[quiet], dst[quiet], mass[quiet]
        arrived = NEAR[qsrc]
        wait = np.zeros(SIZE)
        delay = exits = 0.
    for t in range(HORIZON):
        visits += x
        if detail:
            wait[a < 2] = 0.
            delay += wait.sum()
            if t < HORIZON-1:
                w = qm * np.where(arrived, x[qsrc], wait[qsrc])
                exits += w[arrived].sum()
                wait = np.bincount(qdst, w, minlength=SIZE)
        x = np.bincount(dst, mass*x[src], minlength=SIZE)
    deaths = [float(visits @ (p*(target == SIZE + death-N)).sum(axis=1))
              for death in (STARVED, KILLED)]
    if abs(x.sum()+sum(deaths)-1) > 1e-9:
        raise ArithmeticError("Probability leak")
    record = dict(survival=float(x.sum()), starvation=deaths[0], injury=deaths[1])
    if detail:
        clear = np.bincount(qsrc, qm, minlength=SIZE)
        record.update(reset=float(visits[kept != INDEX4].sum()/visits.sum()),
                      loaded=float(visits[N:].sum()/visits.sum()),
                      defense=float(visits[NEAR & (a >= 2)].sum()/visits[NEAR].sum()),
                      escape=float(visits[NEAR] @ clear[NEAR]/visits[NEAR].sum()),
                      feeding_delay=float(delay/exits))
    return record, visits


def simulate(arms, stay, seed, trials=TRIALS):
    """Couple the same physical random draw across all policies for each start and turn."""
    p, _, _ = design(stay)
    # Local inverse CDF tables, padded with a single absorbing row for dead paths.
    order = np.array([arms[name][0] for name in ARMS], dtype=np.int16)
    actions = np.pad(order, ((0, 0), (0, 1)))
    tables = np.stack([kernel(arms[name], stay)[1] for name in ARMS])
    tables = np.minimum(np.pad(tables, ((0, 0), (0, 1), (0, 0)), constant_values=SIZE),
                        SIZE).astype(np.int16)
    cdf = p.cumsum(axis=1)
    cdf[:, -1] = 1
    # Binary search requires increasing rows, including zero-mass outcomes.
    cdf = np.minimum(1., cdf)
    group = np.arange(len(ARMS))[:, None, None]
    shape = (len(ARMS), len(STARTS), trials)
    state = np.broadcast_to(np.array(STARTS)[None, :, None], shape)
    rng = np.random.default_rng(seed+600000)
    history = np.empty((HORIZON, *shape), dtype=np.int8)
    for t in range(HORIZON):
        a = actions[group, state]
        history[t] = a
        row = (state % N)*4+a
        u = rng.random(shape[1:])
        col = np.zeros(shape, dtype=np.int16)
        for jump in (8, 4, 2, 1):
            col += jump * (u >= cdf[row, col+jump-1])
        state = tables[group, state, col]
    halves = history.reshape(2, HORIZON//2, *shape)
    counts = np.stack([(halves == a).sum(axis=1, dtype=np.int16) for a in range(4)], axis=-1)
    return counts, state < SIZE


def diagnostics(data, arms, stay, visits):
    """Post hoc. Hold the two learned tables fixed while changing only the estimate."""
    memory = data["memory"]
    zero = memory[PHYS]
    choice = (memory != zero)
    move = NEAR & choice & ((memory == 3) | (zero == 3))
    changed = arms["informed"][0] != arms["stale"][0]
    info = dict(can_change=float(visits[choice].sum()/visits.sum()),
                can_change_move=float(visits[move].sum()/visits.sum()),
                did_change_move=float(visits[move & changed].sum()/visits.sum()))
    # Neither diagnostic feeds back into training or into any primary evaluation arm.
    for key, control in (("midpoint", np.mean(data["anchors"])), ("true_input", .65-stay)):
        kept = np.where(gate(data, control), PHYS, INDEX4)
        info[key] = exact((memory[kept], kept, False), stay)[0]["survival"]
    return info


def evaluate(seed, data, condition, trials=TRIALS):
    arms, measured = policies(data, condition)
    stay = TEST_STAY[condition]
    counts, live = simulate(arms, stay, seed, trials)
    scores = {}
    checks = dict(seed=seed, condition=condition, truth=.65-stay,
                  anchor_low=data["anchors"][0], anchor_high=data["anchors"][1])
    for n, name in ((0, "stale"), (4, "4"), (16, "16"), (64, "informed")):
        checks[f"estimate_{n}"] = measured[n]
        checks[f"survival_{n}"] = exact(arms[name], stay)[0]["survival"]
    for i, name in enumerate(ARMS):
        policy = arms[name]
        result, visits = exact(policy, stay, detail=True)
        if name == "informed":
            checks.update(diagnostics(data, arms, stay, visits))
            for k, label in enumerate(("action", "reset")):
                changed = policy[k] != arms["stale"][k]
                checks[label+"_switched"] = float(changed[N:].mean())
                checks[label+"_visits"] = float(visits[changed].sum()/visits.sum())
            before, after = arms["stale"][0], policy[0]
            for key, mask in (("restored", (before >= 2) & (after < 2)),
                              ("deferred", (before < 2) & (after >= 2))):
                checks[key] = float(visits[mask].sum())
        for world in WORLDS[1:]:
            result[world] = exact(policy, stay, world)[0]["survival"]
        per_start = [path_scores(counts[:, i, j][:, live[i, j], :]) for j in range(len(STARTS))]
        result.update(simulated=float(live[i].mean()),
                      **{k: float(np.mean([v[k] for v in per_start])) for k in per_start[0]})
        scores[name] = result
    return scores, checks


def summarize(records, checks, folder=FOLDER):
    rng = np.random.default_rng(14701)
    draws = rng.integers(len(SEEDS), size=(BOOTSTRAPS, len(SEEDS)))
    means, comparisons = [], []
    metrics = list(next(iter(records.values())))
    for label in ("both", *TEST_STAY):
        selected = tuple(TEST_STAY) if label == "both" else (label,)
        values = {a: np.array([[[records[s, c, a][k] for k in metrics]
                               for c in selected] for s in SEEDS]).mean(axis=1) for a in ARMS}
        for name, v in values.items():
            means.append(dict(condition=label, arm=name,
                              **dict(zip(metrics, v.mean(axis=0).tolist(), strict=True))))
            if name == "informed":
                continue
            diff = values["informed"] - v
            low, high = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5], axis=0)
            for j, metric in enumerate(metrics):
                comparisons.append(dict(condition=label, control=name, metric=metric,
                                        difference=float(diff[:, j].mean()),
                                        low=float(low[j]), high=float(high[j])))
    save(folder/"scores.csv", [dict(seed=s, condition=c, arm=a, **v)
                               for (s, c, a), v in records.items()])
    save(folder/"probes.csv", checks)
    save(folder/"means.csv", means)
    save(folder/"contrasts.csv", comparisons)


def replay(folder=FOLDER):
    records, checks = {}, []
    for i, (seed, data) in enumerate(load(folder).items(), 1):
        for condition in TEST_STAY:
            scores, check = evaluate(seed, data, condition)
            for name, score in scores.items():
                records[seed, condition, name] = score
            checks.append(check)
        if i % 16 == 0:
            print(f"Replayed {i} of {len(SEEDS)} paired seeds.", flush=True)
    summarize(records, checks, folder)


if __name__ == "__main__":
    replay()

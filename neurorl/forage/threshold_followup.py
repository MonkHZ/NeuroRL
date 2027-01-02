"""Exploratory replay of extra escapes that replace shelter versus feeding."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from . import threshold as t

OFFSET = 3_000_000
RULES = ("protect_shelter", "protect_feeding", "threshold", "simple_veto")
PAIRS = [(a, b) for a in RULES[:2] for b in RULES[2:]] + [RULES[2:]]


def restricted(params, code, physical, split, joint, *, chosen):
    take = t.choices(params, code, physical, split, joint)[t.GATES.index(chosen)]
    cancel = joint < t.RIDGE
    return np.stack((cancel | (take & (split < 2)), cancel | (take & (split == 2)), take, cancel))


def score(row, *, chosen):
    records = []
    seed = int(row["seed"])
    # Only the evaluation schedule reads this field. Preserve the original identifier in scores.
    shifted = dict(row, seed=str(seed+OFFSET))
    choose = partial(restricted, chosen=chosen)
    for mode in t.PRIMARY:
        scores, _ = t.prior.evaluate(shifted, mode, t.TRIALS[mode], gates=RULES, choose=choose)
        for name in RULES:
            records.append(dict(seed=seed, world=mode, arm=name, **scores[name]))
    return records


def replay(folder=t.FOLDER, workers=1):
    rows = t.load(folder, False)
    chosen = t.read_choice(folder)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [r for batch in pool.map(partial(score, chosen=chosen), rows) for r in batch]
    t.save(folder/"exploratory_scores.csv", records)
    n = len(rows)
    draws = np.random.default_rng(19932).integers(n, size=(12000, n))
    fields = ("survival", "diversity", "stable", "starvation", "injury", "starts", "skipped")
    samples = {a: np.array([[r[k] for k in fields] for r in records if r["arm"] == a])
               .reshape(n, len(t.PRIMARY), len(fields)).mean(axis=1) for a in RULES}
    intervals = []
    for a, b in PAIRS:
        for j, k in enumerate(fields):
            d = samples[a][:, j]-samples[b][:, j]
            lo, hi = np.quantile(d[draws].mean(axis=1), [.025, .975])
            intervals.append(dict(first=a, other=b, metric=k,
                                  difference=float(d.mean()), low=float(lo), high=float(hi)))
    t.save(folder/"exploratory_contrasts.csv", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    replay(workers=parser.parse_args().workers)

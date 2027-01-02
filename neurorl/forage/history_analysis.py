"""Descriptive analysis on common opportunities, after the planned comparisons."""

import csv
from collections import defaultdict

import numpy as np

from .history import FOLDER, HISTORY_TEST, SETTINGS
from .study import save

PHASES = ("before", "first10", "later")


def report(folder=FOLDER):
    # Per-seed numerators and denominators preserve dependence among repeated offers.
    cells = defaultdict(lambda: np.zeros((len(HISTORY_TEST), 5)))
    calibration = defaultdict(lambda: np.zeros(5))
    with (folder/"probes.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])-HISTORY_TEST.start
            n, yes, context, confidence, saved, lost = (
                int(r[k]) for k in ("offers", "followed", "context_yes", "confidence_yes", "saved", "lost"))
            cells[r["world"], r["phase"]][seed] += [
                n, yes*n, context, confidence, n-context if yes else context]
            for group in (r["proposal"], "all"):
                calibration[group, yes] += [n, float(r["predicted_sum"]), saved, lost, context]
    phases = []
    for (world, phase), sample in cells.items():
        n, accepted, context, confidence, differs = sample.sum(axis=0)
        phases.append(dict(world=world, phase=phase, offers=int(n), history=accepted/n,
                           context=context/n, confidence=confidence/n, disagreement=differs/n))
    save(folder/"phases.csv", phases)
    save(folder/"calibration.csv", [
        dict(proposal=kind, followed=take, offers=int(n), prediction=p/n,
             observed=(s-l)/n, saved=int(s), lost=int(l), context_rate=c/n)
        for (kind, take), (n, p, s, l, c) in sorted(calibration.items())])

    # Use opposite transitions to subtract common changes as the agent ages.
    n = len(HISTORY_TEST)
    draws = np.random.default_rng(20932).integers(n, size=(12000, n))
    weights = np.array([np.bincount(x, minlength=n) for x in draws], dtype=float)
    weights = np.vstack([np.ones(n), weights])
    rates = {}
    for key, sample in cells.items():
        totals = weights@sample
        rates[key] = totals[:, 1:4]/totals[:, :1]

    def delta(world, phase):
        return rates[world, phase]-rates[world, "before"]

    rows = []
    for a, b in ((SETTINGS[7], SETTINGS[4]), (SETTINGS[6], SETTINGS[5])):
        for phase in PHASES[1:]:
            contrast = delta(a, phase)-delta(b, phase)
            for name, d in zip(("history", "context", "confidence", "history_minus_context"),
                               (*contrast.T, contrast[:, 0]-contrast[:, 1]), strict=True):
                lo, hi = np.quantile(d[1:], [.025, .975])
                rows.append(dict(start_a=a, start_b=b, phase=phase, arm=name,
                                 difference=float(d[0]), low=float(lo), high=float(hi)))
    save(folder/"adaptation.csv", rows)


if __name__ == "__main__":
    report()

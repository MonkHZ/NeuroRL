"""Phase 0 analysis. Each model family contributes one paired mean per event."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from math import fsum
from statistics import fmean, stdev

from .cards import main_cards, probe_cards
from .chemistry import Appraisal, APPRAISALS, CHANNELS, targets
from .experiments import WORKOUTS
from .runner import read_run


def alpha(units, metric="ordinal"):
    """Krippendorff alpha, units by raters. See Krippendorff §E in docs/protocol.md."""
    if metric not in {"ordinal", "interval"}:
        raise ValueError("Expected ordinal or interval metric")
    rows = [[x for x in row if x is not None] for row in units]
    rows = [row for row in rows if len(row) >= 2]
    counts = Counter(x for row in rows for x in row)
    if len(counts) < 2:
        return None
    # Ordinal distances are squared differences of pooled category midranks.
    ranks = {}
    total = 0
    for x in sorted(counts):
        ranks[x] = x if metric == "interval" else total + counts[x] / 2
        total += counts[x]
    within = fsum(
        fsum((ranks[x]-ranks[y])**2 for x, y in combinations(row, 2)) / (len(row)-1)
        for row in rows
    )
    # sum_{i<j} (x_i-x_j)^2 = n sum_i (x_i-mean)^2
    center = fsum(n*ranks[x] for x, n in counts.items()) / total
    pooled = total * fsum(n*(ranks[x]-center)**2 for x, n in counts.items())
    return 1 - (total-1) * within / pooled


def complete_run(path, plan):
    identity, rows = read_run(path, plan)
    if len(rows) != len(plan):
        raise ValueError(f"{path} has {len(rows)}/{len(plan)} requests. Complete the run before scoring.")
    return identity, rows


def load_ratings(paths, plan):
    ratings, families, models = {}, set(), set()
    if len(paths) != 3:
        raise ValueError("Three family runs required")
    for path in paths:
        (family, model), answers = complete_run(path, plan)
        if family.casefold() in families or model.casefold() in models:
            raise ValueError("Use three distinct family names and three distinct models")
        families.add(family.casefold())
        models.add(model.casefold())
        values = {}
        for key, answer in answers.items():
            req = plan[key]
            for card in answer["ratings"]:
                k = req["task"], req["view"], card["id"]
                if k in values:
                    raise ValueError(f"Duplicate cell {k}")
                values[k] = card
        ratings[(family, model)] = values
    return ratings


def score_labels(paths, plan):
    return summarize(load_ratings(paths, plan), main_cards() + probe_cards())


def summarize(runs, cards, *, exploratory=False):
    """Keep the primary study decision out of exploratory analyses."""
    expected = {(schema, view, c["id"]) for c in cards
                for schema in ("appraisal", "direct") for view in "AB"}
    if any(set(rows) != expected for rows in runs.values()):
        raise ValueError("Incomplete or unexpected event and view combinations")

    ids = [c["id"] for c in cards if c["split"] == "main"]
    if len(ids) != 300 and not exploratory:
        raise ValueError("The primary study requires all 300 main events")
    # Preserve per-card uncertainty and individual view effects.
    summaries, matrices = {}, defaultdict(dict)
    by_view, shifts = defaultdict(list), defaultdict(list)
    for card in cards:
        cid = card["id"]
        summaries[cid] = {}
        for schema, fields in (("appraisal", APPRAISALS), ("direct", CHANNELS)):
            summaries[cid][schema] = {}
            for k in fields:
                a, b = ([rows[schema, view, cid][k] for rows in runs.values()] for view in "AB")
                family_means = [(x+y)/2 for x, y in zip(a, b)]
                matrices[schema, k][cid] = family_means
                summaries[cid][schema][k] = {
                    "mean": fmean(family_means), "between_family_sd": stdev(family_means),
                    "all_ratings_sd": stdev(a+b),
                }
                if card["split"] == "main":
                    shifts[schema, k].extend(abs(x-y) for x, y in zip(a, b))
                    by_view[schema, k, "A"].append(a)
                    by_view[schema, k, "B"].append(b)

    appraisals = {}
    for k in APPRAISALS:
        mat = matrices["appraisal", k]
        coefficient = alpha([mat[cid] for cid in ids])
        appraisals[k] = {
            "ordinal_alpha": coefficient,
            "qualifies": coefficient is not None and coefficient >= .67,
            "alpha_A": alpha(by_view["appraisal", k, "A"]),
            "alpha_B": alpha(by_view["appraisal", k, "B"]),
            "mean_absolute_view_change": fmean(shifts["appraisal", k]),
        }

    # Compare on the same six continuous scales, after transforming each family separately.
    derived = {}
    for cid in ids:
        derived[cid] = [
            asdict(targets(Appraisal(**{k: matrices["appraisal", k][cid][i] for k in APPRAISALS})))
            for i in range(3)
        ]
    channels = {
        k: {"from_appraisals_alpha": alpha([[m[k] for m in derived[cid]] for cid in ids], "interval"),
            "direct_alpha": alpha([matrices["direct", k][cid] for cid in ids], "interval"),
            "direct_mean_absolute_view_change": fmean(shifts["direct", k])}
        for k in CHANNELS
    }
    if exploratory:
        for details in appraisals.values():
            del details["qualifies"]
    summary = {
        "models": [dict(family=f, model=m) for f, m in runs],
        "main_events": len(ids), "excluded_probes": len(cards) - len(ids),
        "appraisals": appraisals, "interval_comparison": channels,
        "diagnostics": diagnostics(cards, summaries),
    }
    if exploratory:
        summary["gate"] = "not evaluated"
    else:
        passing = sum(d["qualifies"] for d in appraisals.values())
        summary.update(gate="pass" if passing >= 7 else "fail", qualifying_dimensions=passing)
    return summary, summaries


def diagnostics(cards, summaries):
    # Secondary hypotheses only. Ties are reported separately from strict trends.
    hypotheses = {
        "distance": ("threat", -1), "health": ("threat", -1),
        "light": ("threat", -1), "escape": ("control", 1),
        "satiety": ("pleasantness", -1), "response": ("approval", 1),
        "warning": ("warning", 1), "teaching": ("teaching", 1),
    }
    report = {}
    for factor, (field, sign) in hypotheses.items():
        groups = defaultdict(dict)
        for c in cards:
            if c.get("factor") == factor:
                groups[c["group"]][c["condition"]] = summaries[c["id"]]["appraisal"][field]["mean"]
        triplets = [tuple(g[j] for j in range(3)) for g in groups.values()]
        report[factor] = {
            "field": field, "expected_direction": "increasing" if sign > 0 else "decreasing",
            "groups": len(triplets),
            "strict": sum(sign*a < sign*b < sign*c for a, b, c in triplets),
            "allowing_ties": sum(sign*a <= sign*b <= sign*c for a, b, c in triplets),
            "means": [fmean(col) for col in zip(*triplets)],
        }
    damage = [c for c in cards if c.get("factor") == "health"]
    report["damage"] = {"events": len(damage), "negative_pleasantness": sum(
        summaries[c["id"]]["appraisal"]["pleasantness"]["mean"] < 0 for c in damage)}
    return report


def score_actions(path, plan):
    (family, model), answers = complete_run(path, plan)
    output = {"family": family, "model": model, "workouts": {}}
    for w, (channel, elevated, sweep, choices) in WORKOUTS.items():
        results = []
        for value in sweep:
            cases = defaultdict(dict)
            for key, req in plan.items():
                if req["workout"] == w and req["value"] == value:
                    cases[req["case"]][req["arm"]] = answers[key]["action"]
            if len(cases) != 5 or any(set(c) != {"hidden", "baseline", "raised"} for c in cases.values()):
                raise ValueError("Incomplete action triplets")
            rates = {arm: fmean(c[arm] == choices[0] for c in cases.values())
                     for arm in ("hidden", "baseline", "raised")}
            results.append({"value": value, "scenes": len(cases), "choice_rate": rates,
                            "raised_minus_baseline": rates["raised"]-rates["baseline"],
                            "changed_action": sum(c["baseline"] != c["raised"] for c in cases.values())})
        output["workouts"][w] = dict(channel=channel, high=elevated, choice=choices[0], results=results)
    return output

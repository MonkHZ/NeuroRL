"""Reproduce the published pilot without calling a model or fitting parameters."""

import csv
from dataclasses import asdict
from math import isclose

from . import DATA, RESULTS
from .chemistry import APPRAISALS, CHANNELS, Appraisal, settings, targets

TABLE = (*CHANNELS, "horizon", "entropy_ratio", "risk_q")


def source_rows():
    with (DATA / "pilot.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if [r["id"] for r in rows] != [f"E{i}" for i in range(1, 13)]:
        raise ValueError("Expected the twelve pilot cards in E1–E12 order")
    return rows


def replay():
    records, mismatches = {}, []
    for row in source_rows():
        key = row["id"]
        appraisal = Appraisal(**{k: int(row.get(k, 0)) for k in APPRAISALS})
        prev = float(row["previous_threat"])
        target = targets(appraisal, prev)
        computed = {**asdict(target), **settings(target)}
        records[key] = dict(id=key, event=row["event"], **computed)
        for k in TABLE:
            tolerance = .5 if k == "horizon" else .005
            if abs(computed[k] - float(row[k])) > tolerance + 1e-10:
                mismatches.append(f"{key} {k} computed {computed[k]:.6f}, printed {row[k]}")
    return records, mismatches


def checks(r):
    """Thirteen explicit assertions grouped by the eight comparisons on p. 18."""
    return {
        "Alarm decreases with distance": r["E1"]["alarm"] > r["E2"]["alarm"] > r["E3"]["alarm"],
        "Stress decreases with distance": r["E1"]["stress"] > r["E2"]["stress"] > r["E3"]["stress"],
        "Confinement raises stress": r["E4"]["stress"] > r["E1"]["stress"],
        "Confinement lowers patience": r["E4"]["patience"] < r["E1"]["patience"],
        "Confinement shortens the horizon": r["E4"]["horizon"] < r["E1"]["horizon"],
        "Eating when hungry raises liking more": r["E5"]["liking"] > r["E6"]["liking"],
        "Warm tone raises bond": r["E7"]["bond"] > r["E8"]["bond"],
        "Warm tone raises liking": r["E7"]["liking"] > r["E8"]["liking"],
        "Warm tone raises patience": r["E7"]["patience"] > r["E8"]["patience"],
        "E9 raises alarm and stress": r["E9"]["alarm"] > .2 and r["E9"]["stress"] > .2,
        "E10 leads attention and raises sample weight":
            all(r["E10"]["attention"] > v["attention"] for k, v in r.items() if k != "E10")
            and isclose(r["E10"]["sample_weight"], 1.92),
        "E11 raises liking and clears target stress":
            isclose(r["E11"]["liking"], .70) and r["E11"]["stress"] == 0,
        "Repeated failure lowers patience": r["E12"]["patience"] < .5,
    }


def write_pilot(folder=RESULTS):
    rows, errors = replay()
    outcomes = checks(rows)
    errors.extend(k for k, passed in outcomes.items() if not passed)
    if errors:
        raise ValueError("\n".join(errors))
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "pilot.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows["E1"]), lineterminator="\n")
        writer.writeheader()
        for record in rows.values():
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in record.items()})
    print(f"Pilot matched {len(rows) * len(TABLE)} displayed values within rounding.")
    print(f"{sum(outcomes.values())}/{len(outcomes)} directional and numerical checks passed.")
    return rows, outcomes

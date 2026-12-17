"""Summarize paired benchmark runs without accessing any model or API."""

import csv
from statistics import fmean

from .lake import ARMS, FOLLOWUP_ARMS, SEEDS, FOLLOWUP_SEEDS, CHECKPOINTS, paired_delta

LEARNERS = {
    "tabular-q": "Q-learning", "tabular-sarsa": "SARSA",
    "SmolLM2-q": "SmolLM2", "Granite-q": "Granite", "Qwen-q": "Qwen",
}


def aggregate(folder, followup=False):
    arms, seeds = (FOLLOWUP_ARMS, FOLLOWUP_SEEDS) if followup else (ARMS, SEEDS)
    contrasts = [("fixed", "native"), ("adaptive", "native"), ("adaptive", "fixed")]
    if followup:
        contrasts.extend([("pain", "native"), ("fixed", "pain"), ("adaptive", "pain"),
                          ("fixed", "progress_pain")])
    records = []
    for name, label in LEARNERS.items():
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            data = list(csv.DictReader(f))
        cells = {}
        for row in data:
            key = row["condition"], int(row["steps"]), row["arm"], int(row["seed"])
            if key in cells or row["features"] + "-" + row["algorithm"] != name:
                raise ValueError(f"Duplicate or mismatched record in {name}")
            probs = [float(row[k]) for k in ("goal", "hole", "timeout")]
            if not all(0 <= v <= 1+1e-9 for v in probs) or abs(sum(probs)-1) > 1e-9:
                raise ValueError("Invalid episode probabilities")
            cells[key] = probs
        for condition in ("standard", "transfer"):
            for step in CHECKPOINTS:
                sample = {a: {s: cells.pop((condition, step, a, s)) for s in seeds} for a in arms}
                by_arm = {a: {s: sample[a][s][0] for s in seeds} for a in arms}
                means = {a: [100*fmean(col) for col in zip(*sample[a].values())] for a in arms}
                deltas = {f"{a} - {b}": paired_delta(by_arm[a], by_arm[b]) for a, b in contrasts}
                records.append(dict(learner=label, condition=condition, steps=step, means=means, deltas=deltas))
        if cells:
            raise ValueError("Unexpected cells in " + name)
    return records


def comparison(folder):
    """Generate GitHub-readable tables from saved seed-level results."""
    lines = ["# FrozenLake reward comparison", "",
             "Every cell in the first table of each section is mean goal probability in percent. "
             "Each row covers 20 seeds after 20,000 training steps. The last three learners use "
             "a linear Q-learning head on frozen model features.", "",
             "Differences are percentage points with paired 95% intervals over training seeds. "
             "Positive differences favor the first reward in the column heading.", ""]
    for followup in (False, True):
        arms = FOLLOWUP_ARMS if followup else ARMS
        root = folder / "followup" if followup else folder
        records = aggregate(root, followup)
        title = "Exploratory follow-up on fresh seeds" if followup else "Initial comparison"
        for condition in ("standard", "transfer"):
            subset = [r for r in records if r["condition"] == condition and r["steps"] == CHECKPOINTS[-1]]
            lines += [f"## {title} · {condition}", "",
                      "| Learner | " + " | ".join(a.replace("_", " + ").title() for a in arms) + " |",
                      "|---|" + "---:|"*len(arms)]
            for item in subset:
                lines.append("| " + item["learner"] + " | " +
                             " | ".join(f"{item['means'][a][0]:.2f}" for a in arms) + " |")
            cols = list(subset[0]["deltas"])
            for group in (cols[:3], cols[3:]):
                if not group:
                    continue
                lines += ["", "| Learner | " + " | ".join(k.replace("_", " + ").title() for k in group) + " |",
                          "|---|" + "---:|"*len(group)]
                for item in subset:
                    deltas = [item["deltas"][k] for k in group]
                    formatted = [f"{d:+.2f} ({lo:+.2f}, {hi:+.2f})" for d, lo, hi in deltas]
                    lines.append("| " + item["learner"] + " | " + " | ".join(formatted) + " |")
            lines.append("")
        with (root / "outcomes.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["learner", "condition", "steps", "reward", "goal_pct", "hole_pct", "timeout_pct"])
            for record in records:
                for a, metrics in record["means"].items():
                    writer.writerow([record["learner"], record["condition"], record["steps"], a,
                                     *(f"{m:.5f}" for m in metrics)])
    lines += ["## Reading the data", "",
              "The [protocol](../../docs/benchmark.md) describes the arms and transfer condition. "
              "See [initial outcomes](outcomes.csv) and [follow-up outcomes](followup/outcomes.csv) "
              "for goal, hole and timeout probabilities at each checkpoint. Seed-level files give "
              "probabilities on a 0–1 scale. Policy files use zero-based tile indices and the letters "
              "L, D, R and U for left, down, right and up. Multiple letters indicate a uniform tie.", ""]
    (folder / "comparison.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")

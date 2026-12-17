"""Recompute both experiments from recorded decisions and publish paired comparisons."""

import csv
from itertools import product
import json
from pathlib import Path

from . import strength, study
from .analysis import aggregate, export, replay, selection
from .evaluation import reference
from .world import ACTIONS, GRID, WORLDS

LABELS = {"survival": "Survival alone", "injury": "Injury penalty", "balanced": "Balanced fixed",
          "tuned": "Tuned fixed", "body": "Body only", "stress": "Stress only", "adaptive": "Adaptive"}
LEVELS = {"balanced": "0%", "adaptive": "100%"}


def ci(values):
    mean, low, high = values
    return f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]"


def passes(switch, survival):
    return switch[1] > 0 and survival[1] > -3


def table(header, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    return ["", line(header), line(["---"] + ["---:"]*(len(header)-1)), *map(line, rows), ""]


def contrast_rows(delta, contrasts):
    for label, key in contrasts:
        switch, survival, actions = (delta[*key, k] for k in ("viable2", "survival", "effective"))
        yield [label, ci(switch), ci(survival), ci(actions), "Yes" if passes(switch, survival) else "No"]


def comparison(title, delta, contrasts):
    return table([title, "Viable switches (pp)", "Survival (pp)", "Effective actions", "Passes both"],
                 contrast_rows(delta, contrasts))


def markdown(fixed, choices, means, delta, more, tests):
    q, world = "Q-learning", "standard"
    key = q, "adaptive", "tuned", world
    win = passes(delta[*key, "viable2"], delta[*key, "survival"])
    decision = "met" if win else "did not meet"
    lines = [
        "# Foraging under hunger and danger", "",
        f"**Adaptive weighting {decision} the joint criterion in Q-learning.** "
        f"Compared with tuned fixed rewards, the change in viable switching was {ci(delta[*key, 'viable2'])} "
        f"percentage points. The survival change was {ci(delta[*key, 'survival'])} points.", "",
        "A **viable switch** means a policy changes actions when one need changes and each action "
        "is within two percentage points of optimal 30-turn survival if followed by optimal play. "
        "We weight the hunger, health and danger tests equally. A useful local choice can still lead "
        "to trouble if the agent plays poorly afterward. **Survival** follows the learned policy for "
        "all 60 turns. **Effective actions** measure how evenly actions are used, from one to four. "
        "Each policy is greedy and deterministic.", "",
        "The [original protocol](../../docs/forage.md) requires a positive lower interval endpoint for "
        "viable switching and a survival lower endpoint above −3 points. Intervals are paired, two-sided "
        "95% t intervals over training seeds. Only the standard Q-learning contrast against tuned "
        "fixed weights was primary. Other comparisons are exploratory and unadjusted for multiplicity.", "",
        "## Q-learning across 24 paired seeds", "",
        "Each row averages 24 separately scored policies. The survivors column counts effective actions "
        "using only paths that finish all 60 turns, a supplementary analysis added after the first run.",
    ]
    def metrics(arm):
        return means[q, arm, world]

    lines += table(["Reward", "Viable switches", "All switches", "Effective actions", "Survivors only",
                    "Survive", "Starve", "Die of injury"],
                   ([LABELS[a], f"{m['viable2']:.2%}", f"{m['switch']:.2%}", f"{m['effective']:.2f}",
                     f"{m['survivor_effective']:.2f}", f"{m['survival']:.2%}", f"{m['starvation']:.2%}",
                     f"{m['injuries']:.2%}"] for a in study.VARIANTS for m in [metrics(a)]))
    lines += ["### What the agent did", "",
              "Action shares count all decisions before death or the time limit. Food and hits are "
              "expected totals per episode. Longer survival allows more food and more exposure."]
    lines += table(["Reward", *map(str.title, ACTIONS), "Retained food", "Hits", "Live turns"],
                   ([LABELS[a], *[f"{m[k]:.2%}" for k in ACTIONS],
                     *[f"{m[k]:.2f}" for k in ("food", "hits", "turns")]]
                    for a in study.VARIANTS for m in [metrics(a)]))
    lines += ["### Where the switching changed"]
    items = [("Hunger", "viable2_hunger"), ("Health", "viable2_health"), ("Predator", "viable2_danger"),
             ("All factors, 1 point", "viable1"), ("All factors, 2 points", "viable2"),
             ("All factors, 5 points", "viable5"), ("All factors, no viability check", "switch")]
    lines += table(["Test", "Tuned fixed", "Adaptive", "Change (pp)"],
                   ([label, f"{metrics('tuned')[k]:.2%}", f"{metrics('adaptive')[k]:.2%}",
                     ci(delta[*key, k])] for label, k in items))
    lines += ["### Adaptive minus each control"]
    lines += comparison("Control", delta, ((LABELS[a], (q, "adaptive", a, world)) for a in study.VARIANTS[:-1]))
    lines += ["## Other learners and changed conditions", "",
              "Every row compares adaptive with tuned fixed weights. The first two learners update online. "
              "The fitted table and three linear heads use identical offline batches. Each language model "
              "supplies a frozen representation. Only the heads learn. Compare rewards within each row."]
    lines += comparison("Learner", delta, ((l, (l, "adaptive", "tuned", world)) for l in study.LEARNERS))
    lines += ["### Transfer without retraining", "",
              "The same policies face poorer food yields or more dangerous encounters. The viability "
              "calculation uses that world's survival probabilities."]
    lines += comparison("Q-learning", delta, ((w.title(), (q, "adaptive", "tuned", w)) for w in WORLDS))
    lines += ["### Fixed weights chosen on separate validation seeds"]
    lines += table(["Learner", "Food", "Safety"], ([l, f"{r.food:g}", f"{r.safety:g}"] for l, r in fixed.items()))
    lines += ["## Follow-up with 48 fresh training seeds", "",
              "The [strength protocol](../../docs/strength.md) mixes balanced fixed and fully adaptive "
              "rewards. Each learner selects a strength on 16 separate validation seeds. The test scores "
              "below never affect selection. A selected zero means the policy uses balanced fixed weights."]
    rows = []
    for learner in strength.LEARNERS:
        for arm in strength.VARIANTS:
            m = more[learner, arm, world]
            label = LEVELS.get(arm, LABELS.get(arm, arm))
            rows.append([learner, label, "Selected" if arm == choices[learner].name else "—",
                         f"{m['viable2']:.2%}", f"{m['survival']:.2%}", f"{m['effective']:.2f}",
                         f"{m['survivor_effective']:.2f}"])
    lines += table(["Learner", "Strength or control", "Validation", "Viable switches", "Survival",
                    "Effective actions", "Survivors only"], rows)
    lines += ["### Selected strength minus each control", "",
              "Comparing a selected zero with balanced fixed is an identity check."]
    lines += comparison("Learner and control", tests,
                        ((f"{l} vs {LABELS[a]}", (l, choices[l].name, a, world))
                         for l in strength.LEARNERS for a in ("balanced", "tuned", "survival", "injury")))
    lines += ["### Full strength minus each control in the fresh Q-learning data", "",
              "These endpoints describe the strength sweep. They do not replace the setting chosen on validation."]
    lines += comparison("Control", tests, ((LABELS[a], (q, "adaptive", a, world))
                                           for a in ("balanced", "tuned", "survival", "injury")))
    lines += ["## Audit trail", "",
              "The standard and shifted tests share training seeds and are correlated. The intervals measure "
              "training variation in this world, conditional on the fixed validation choices. "
              "Counterfactual probes give rare and common states equal weight within each factor. "
              "Action counts depend on the states the agent visits. Neither measure establishes "
              "spontaneous variation given the same observation or long-term strategic diversity.", "",
              "The files below contain all learners, seeds, comparisons and conditions. Scores use fractions "
              "for rates. Contrasts use percentage points for rates and original units for counts. "
              "The survivor diagnostic is available for the standard world only.", "",
              "- Original study — [validation](validation.csv), [decisions](policies.csv), [scores](scores.csv), "
              "[means](means.csv), [contrasts](contrasts.csv)",
              "- Strength sweep — [validation](strength_validation.csv), [decisions](strength_policies.csv), "
              "[scores](strength_scores.csv), [means](strength_means.csv), [contrasts](strength_contrasts.csv)"]
    return "\n".join(lines) + "\n"


def explorer(folder, means, delta):
    """Embed only scored, validated fields. The standalone file makes no requests."""
    learners = {}
    keys = (*ACTIONS, "viable2", "viable2_hunger", "viable2_health", "viable2_danger",
            "survival", "effective")
    for learner in study.LEARNERS:
        entry = learners[learner] = {"means": {}, "delta": {}, "policy": {}}
        for arm in study.VARIANTS:
            entry["policy"][arm] = {}
            entry["means"][arm] = {w: {k: means[learner, arm, w][k] for k in keys} for w in WORLDS}
            if arm != "adaptive":
                entry["delta"][arm] = {w: {k: delta[learner, "adaptive", arm, w, k]
                                          for k in ("viable2", "survival", "effective")} for w in WORLDS}
    with (folder / "policies.csv").open(encoding="utf8") as file:
        for row in csv.DictReader(file):
            learners[row["learner"]]["policy"][row["arm"]][int(row["seed"])] = row["decisions"]
    viable = {}
    for world in WORLDS:
        scores = reference(world)
        viable[world] = (scores.max(axis=1, keepdims=True) - scores <= .02 + 1e-12).tolist()
    data = dict(learners=learners, viable=viable, labels=LABELS, seeds=list(study.TEST))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    page = template.replace("__RECORDS__", payload)
    (folder / "explorer.html").write_text(page, encoding="utf8", newline="\n")


def report(folder=study.OUTPUT):
    fixed = selection(folder / "validation.csv", study.LEARNERS, study.VALIDATION, GRID, study.choose_fixed)
    chosen = selection(folder / "strength_validation.csv", strength.LEARNERS, strength.VALIDATION,
                       strength.STRENGTHS, strength.choose)
    original = replay(folder, "", study.LEARNERS, study.VARIANTS, study.TEST, WORLDS)
    fresh = replay(folder, "strength_", strength.LEARNERS, strength.VARIANTS, strength.TEST, ("standard",))
    contrasts = product(study.LEARNERS, ["adaptive"], study.VARIANTS[:-1], WORLDS)
    sweep = product(strength.LEARNERS, strength.VARIANTS[:5], ("balanced", "tuned", "survival", "injury"),
                    ["standard"])
    means, delta = aggregate(original, study.TEST, contrasts)
    more, tests = aggregate(fresh, strength.TEST, sweep)
    export(folder, "", means, delta)
    export(folder, "strength_", more, tests)
    explorer(folder, means, delta)
    text = markdown(fixed, chosen, means, delta, more, tests)
    (folder / "comparison.md").write_text(text, encoding="utf8", newline="\n")

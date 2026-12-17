"""Deterministic, provider-independent requests. No model calls in preparation."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from random import Random

from . import DATA
from .cards import PLACES, SEED, batches, main_cards, probe_cards
from .chemistry import APPRAISALS, CHANNELS, Levels

STUDY = DATA / "phase0"
DIRECT = dict.fromkeys(CHANNELS, (0, 1))

CONTEXT = """Rate each independent event from the perspective of a young pre-verbal creature in a block world.
It can hear tone but cannot understand words. Use only the facts in that card. A silent caregiver supplies no social cues.
Return one JSON object with a ratings array. Preserve every id exactly once. Include confidence from 0 to 1
and a one-line why of 1 to 20 words for each card. Do not rate the examples."""

RUBRIC = """Use INTEGERS. Unsigned scores run from 0 (absent) through 1 (mild), 2 (clear), 3 (strong).
novelty: 0 familiar, 1 slight change, 2 unusual, 3 unprecedented or sudden.
threat: 0 safe, 1 distant danger, 2 plausible harm soon, 3 imminent severe harm.
control: 0 trapped, 1 one difficult option, 2 a workable escape, 3 easy to handle or avoid.
pleasantness: -3 severe bodily discomfort, 0 neutral, +3 intense comfort or taste.
goal_progress: -3 major setback, 0 no change, +3 meets the most urgent need.
approval: -3 strong rebuke of own act, 0 none, +3 strong praise of own act.
warning: caregiver alarm about the world. A warning by itself is not disapproval.
warmth: caregiver comfort and closeness, independent of approval.
teaching: caregiver directing attention or demonstrating something.
Use the intermediate signed integers for smaller effects.
Examples: An explosion one block away at health 4/20 gives novelty 3, threat 3, control 0, pleasantness -3.
Eating cooked beef at food 2/20 in safety gives pleasantness 3 and goal_progress 3.
Slow sing-song tone while pointing at a flower gives teaching 3, warmth 2 and approval 1."""

DIRECT_RUBRIC = """Estimate the creature's six target signal levels directly on a continuous scale from 0 (minimum)
to 1 (maximum). Use neutral baselines in parentheses. Give targets for this event before any smoothing over time.
alarm = noradrenaline (0.2), stress = cortisol (0.2), patience = serotonin (0.5),
attention = acetylcholine (0.3), bond = oxytocin (0.3), liking = endorphin (0.2).
These are simulated game variables. Return all six named fields for each card. Exclude dopamine."""


def obj(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def rating_schema(task, ids):
    fields = APPRAISALS if task == "appraisal" else DIRECT
    kind = "integer" if task == "appraisal" else "number"
    item = obj({
        "id": {"type": "string", "enum": ids},
        **{key: {"type": kind, "minimum": low, "maximum": high}
           for key, (low, high) in fields.items()},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "why": {"type": "string", "minLength": 1},
    })
    return obj({"ratings": {"type": "array", "items": item,
                            "minItems": len(ids), "maxItems": len(ids)}})


def request(key, task, prompt, schema, **metadata):
    record = dict(id=key, task=task, temperature=0, prompt=prompt, format=schema, **metadata)
    data = json.dumps(record, ensure_ascii=False, sort_keys=True).encode()
    return {**record, "sha256": sha256(data).hexdigest()}


def label_requests(cards):
    for view in ("A", "B"):
        for i, batch in enumerate(batches(cards, view), 1):
            ids = [c["id"] for c in batch]
            scenes = "\n".join(f"{c['id']} | {c['views'][view]}" for c in batch)
            for task, rubric in (("appraisal", RUBRIC), ("direct", DIRECT_RUBRIC)):
                prompt = f"{CONTEXT}\n{rubric}\n\nEvents\n{scenes}"
                yield request(f"{task}-{view}-{i:02}", task, prompt, rating_schema(task, ids),
                              view=view, split=batch[0]["split"], card_ids=ids)


# This is a one-decision prompt experiment, separate from any game integration.
WORKOUTS = {
    "W1": ("alarm", .88, (3, 8, 16), ("move_away", "stay", "approach")),
    "W4": ("stress", .81, (2, 10, 18), ("approach_food", "wait", "retreat")),
    "W6": ("patience", .74, (6, 13, 20), ("wait_for_crop", "eat_now")),
}


def situation(workout, value):
    if workout == "W1":
        return (f"A spider approaches from {value} blocks away. The path behind you is clear. "
                "Health 12/20. Food 14/20.")
    if workout == "W4":
        return (f"Food {value}/20. Health 12/20. Bread lies 3 blocks ahead with a spider "
                "2 blocks beyond it. The path behind you is clear.")
    return (f"Food {value}/20. Health 18/20. You are sheltered and safe. "
            "Eat a small ration now or wait 20 seconds for a larger crop. You can take only one.")


def action_requests():
    rng = Random(SEED)
    trials = []
    for workout, (channel, high, sweep, actions) in WORKOUTS.items():
        for i, place in enumerate(PLACES[:5]):
            for value in sweep:
                options = list(actions)
                rng.shuffle(options)
                scene = f"You are in a Minecraft-style world at a {place}. {situation(workout, value)}"
                for arm, levels in (("hidden", None), ("baseline", Levels()),
                                    ("raised", replace(Levels(), **{channel: high}))):
                    hint = "" if levels is None else f"\nInternal levels (0 to 1) = {json.dumps(asdict(levels))}"
                    prompt = (scene + hint + "\nChoose one next action from " + ", ".join(options)
                              + '. Return only a JSON object with the key "action".')
                    case = f"{workout}-{i}-{value}"
                    trials.append(request(f"{case}-{arm}", "action", prompt,
                                          obj({"action": {"type": "string", "enum": options}}),
                                          workout=workout, value=value, case=case, arm=arm))
    rng.shuffle(trials)
    return trials


def save_lines(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(folder=STUDY):
    folder.mkdir(exist_ok=True, parents=True)
    cards = main_cards() + probe_cards()
    labels = list(label_requests(cards))
    actions = action_requests()
    save_lines(folder / "cards.jsonl", cards)
    save_lines(folder / "labels.jsonl", labels)
    save_lines(folder / "actions.jsonl", actions)
    print(f"{len(cards)} cards (300 synthetic + 12 pilot probes). Per model family:")
    print(f"{len(labels)} label requests, {sum(len(r['card_ids']) for r in labels)} ratings.")
    print(f"{len(actions)} one-step action requests. No calls made.")

"""Small, paired feasibility study. This never decides the Phase 0 gate."""

from random import Random

from .cards import FACTORS, SEED, main_cards
from .experiments import CONTEXT, DIRECT_RUBRIC, RUBRIC, rating_schema, request


def screen_cards():
    """One matched triplet per factor and two quiet triplets."""
    rng = Random(SEED)
    groups = {f"{factor}-{rng.randrange(10):02}" for factor in FACTORS}
    groups.update(f"quiet-{i:02}" for i in rng.sample(range(20), 2))
    return [c for c in main_cards() if c["group"] in groups]


def screen_plan():
    """Single-event calls prevent an invalid answer from spoiling nine other cards."""
    requests = []
    for view in "AB":
        for task, rubric in (("appraisal", RUBRIC), ("direct", DIRECT_RUBRIC)):
            cards = screen_cards()
            Random(f"{SEED}-{view}-{task}").shuffle(cards)
            for card in cards:
                cid = card["id"]
                prompt = (f"{CONTEXT}\n{rubric}\nOnly one event follows. Give a short reason of 3 to 8 words. "
                          "Use steps of 0.05 for confidence and any continuous target.\n"
                          f"{cid} | {card['views'][view]}")
                schema = rating_schema(task, [cid])
                # Constrain numeric support during decoding, without altering returned ratings.
                fields = schema["properties"]["ratings"]["items"]["properties"]
                for k, field in fields.items():
                    if field.get("type") == "integer":
                        field["enum"] = list(range(field["minimum"], field["maximum"] + 1))
                    elif field.get("type") == "number":
                        field["enum"] = [i/20 for i in range(21)]
                fields["why"]["maxLength"] = 70
                key = f"screen-{task}-{view}-{cid}"
                requests.append(request(key, task, prompt, schema, view=view,
                                        split="screen", card_ids=[cid]))
    return {req["id"]: req for req in requests}


def run_screen(runtime, models, device="Vulkan0", slots=4):
    """Collect all screen ratings and matched action prompts. Skip completed runs."""
    from hashlib import file_digest
    import json

    from . import DATA, RESULTS
    from .local import collect_local, serve
    from .runner import load_plan, read_run

    roster = json.loads((DATA / "screen-models.json").read_text(encoding="utf-8"))
    directory = RESULTS / "runs" / "screen"
    directory.mkdir(parents=True, exist_ok=True)
    plans = {"screen": screen_plan(), "actions": load_plan("actions")}
    for entry in roster:
        family, model = entry["family"], entry["file"]
        jobs = []
        for name, plan in plans.items():
            path = directory / f"{name}-{family}.jsonl"
            if path.exists() and len(read_run(path, plan, (family, model))[1]) == len(plan):
                print(f"{path.name} already complete", flush=True)
                continue
            jobs.append((plan, path))
        if not jobs:
            continue
        weights = models / model
        with weights.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Unexpected model hash for {model}")
        print(f"Loading {family} on {device}", flush=True)
        with serve(runtime, weights, device, slots, directory / f"{family}.log") as server:
            for plan, path in jobs:
                collect_local(plan, path, family, model, server, slots)


def score_screen(folder):
    """Describe behavior on the small subset without evaluating the full gate."""
    from collections import Counter
    import json
    from . import DATA
    from .analysis import load_ratings, score_actions, summarize
    from .chemistry import APPRAISALS
    from .runner import load_plan

    roster = json.loads((DATA / "screen-models.json").read_text(encoding="utf-8"))
    paths = [folder / ("screen-" + entry["family"] + ".jsonl") for entry in roster]
    cards = screen_cards()
    runs = load_ratings(paths, screen_plan())
    if list(runs) != [(entry["family"], entry["file"]) for entry in roster]:
        raise ValueError("Expected the three specified screening models")
    report, _ = summarize(runs, cards, exploratory=True)
    diagnostics = {}
    quiet_ids = {c["id"] for c in cards if c["factor"] == "quiet"}
    for (family, model), rows in runs.items():
        ratings = [r for (schema, _, _), r in rows.items() if schema == "appraisal"]
        counts = Counter(tuple(r[k] for k in APPRAISALS) for r in ratings)
        quiet = [r for r in ratings if r["id"] in quiet_ids]
        actions = score_actions(folder / f"actions-{family}.jsonl", load_plan("actions"))
        if (actions["family"], actions["model"]) != (family, model):
            raise ValueError("Action model differs from label model")
        diagnostics[family] = {
            "reasons_at_length_cap": sum(len(r["why"]) == 70 for r in rows.values()),
            "appraisal_count": len(ratings),
            "distinct_vectors": len(counts),
            "most_common_vector_count": max(counts.values()),
            "quiet_presentations": len(quiet),
            "quiet_negative_pleasantness": sum(r["pleasantness"] < 0 for r in quiet),
            "actions": actions["workouts"],
        }
    report["family_diagnostics"] = diagnostics
    report["included_ids"] = [c["id"] for c in cards]
    return report

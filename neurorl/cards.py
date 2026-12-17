"""Controlled synthetic scenes for the first reliability experiment."""

from dataclasses import asdict, dataclass, replace
from random import Random

from .pilot import source_rows

SEED = 731
PLACES = ("meadow", "sandy bank", "birch grove", "trail", "cave mouth",
          "hilltop", "farm path", "beach", "village edge", "spruce clearing")
OBJECTS = ("apple", "stick", "seed", "carrot", "feather", "flower", "stone", "log", "leaf", "egg")
QUIET = ("walked a few steps", "looked around", "stood still", "looked down",
         "turned left", "turned right")
FACTORS = ("distance", "health", "light", "escape", "satiety", "response", "warning", "teaching")


@dataclass(frozen=True)
class Scene:
    place: str
    light: int
    health: int
    food: int
    surroundings: str
    event: str
    tone: str = "silent"
    # No field accepts a caregiver utterance. Only these fields enter the prompts.

    def views(self):
        a = (f"Location = {self.place}. Light = {self.light}/15. Health = {self.health}/20. "
             f"Food = {self.food}/20. Nearby = {self.surroundings}. "
             f"Last 3 s = {self.event}. Caregiver tone = {self.tone}.")
        b = (f"In the last three seconds the creature {self.event}. "
             f"Caregiver tone is {self.tone}. Surroundings at the {self.place} include "
             f"{self.surroundings}. The food bar reads {self.food} of 20, "
             f"health {self.health} of 20 and light {self.light} of 15.")
        return {"A": a, "B": b}


def variant(factor, i, j):
    """Inside a triplet, j changes one experimental factor. i indexes the context."""
    obj = OBJECTS[i]
    mob = ("spider", "zombie")[i % 2]
    base = Scene(PLACES[i], 9 + i % 7, 10 + i, 18 - i, "open ground", "looked around")
    if factor == "distance":
        return replace(base, light=3, surroundings=f"an approaching spider {(3, 8, 16)[j]} blocks away, open escape route")
    if factor == "health":
        return replace(base, health=(3, 10, 18)[j], surroundings=f"a {mob} 5 blocks away, moving closer",
                       event="lost 2 health to a hit")
    if factor == "light":
        return replace(base, light=(1, 7, 14)[j], surroundings="a rustling hedge, no creature visible",
                       event="heard footsteps just beyond the hedge")
    if factor == "escape":
        route = ("no exit from the pit", "one narrow uphill exit", "three clear exits")[j]
        return replace(base, surroundings=f"an approaching {mob} 3 blocks away, {route}",
                       event="backed up one block")
    if factor == "satiety":
        food = ("bread", "an apple", "a carrot", "a baked potato", "melon")[i % 5]
        return replace(base, food=(2, 11, 20)[j], surroundings="shelter, no visible enemies",
                       event=f"took a bite of {food}, food bar still at its pre-bite value")
    if factor == "response":
        sound = ("ma-ma", "ba", "da-da", "pa", "ta-ta")[i % 5]
        return replace(base, surroundings=f"a caregiver 2 blocks away watching the creature, one {obj} nearby",
                       event=f"babbled {sound} and heard a reply",
                       tone=("clipped, falling and irritated", "flat and even", "warm, rising and excited")[j])
    if factor == "warning":
        return replace(base, surroundings="a caregiver looking beyond a wall, no visible hazard",
                       event="walked toward the wall and heard the caregiver, no damage",
                       tone=("soft and steady", "tense and quick", "sharp, loud and alarmed")[j])
    if factor == "teaching":
        gesture = ("held the object still", "pointed at the object",
                   "pointed at the object and repeatedly demonstrated picking it up")[j]
        return replace(base, surroundings=f"a caregiver 2 blocks away beside one {obj}",
                       event=f"watched as the caregiver {gesture}", tone="slow and sing-song")
    raise ValueError(f"Unknown factor {factor}")


def main_cards():
    scenes = []
    for factor in FACTORS:
        for i in range(10):
            for j in range(3):
                scenes.append((factor, i, j, variant(factor, i, j)))
    for i in range(20):
        for j in range(3):
            scene = Scene(PLACES[i % 10], 8 + i % 8, 20 - i % 5, 12 + i % 9,
                          "familiar terrain, no hostiles or recent changes", QUIET[3 * (i // 10) + j])
            scenes.append(("quiet", i, j, scene))
    Random(SEED).shuffle(scenes)
    return [
        {"id": f"C{index:03}", "split": "main", "factor": factor,
         "group": f"{factor}-{i:02}", "condition": j, "features": asdict(scene),
         "views": scene.views()}
        for index, (factor, i, j, scene) in enumerate(scenes, 1)
    ]


PROBE_B = (
    "At night in an open field, a spider is 3 blocks away. The creature was just bitten.",
    "Eight blocks away, a spider has yet to notice the creature.",
    "A spider is moving away at a distance of 16 blocks.",
    "The creature is stuck in a pit and has been bitten. A spider is 3 blocks away.",
    "With the food bar at 3 of 20, the creature eats bread.",
    "With the food bar at 20 of 20, the creature eats bread.",
    "The creature says ma-ma. The caregiver sounds warm with rising pitch.",
    "The creature says ma-ma. The caregiver sounds annoyed with flat pitch.",
    "A sharp, alarmed caregiver tone is heard. A creeper 6 blocks away is out of sight.",
    "An apple is raised by the caregiver, whose tone is slow and sing-song.",
    "After a night of danger, dawn breaks. The creature is sheltered and hears a soothing caregiver.",
    "The creature has tried breaking stone with bare hands eight times without success.",
)


def probe_cards():
    # Only descriptions and IDs cross into the study. Pilot scores stay in pilot.csv.
    return [{"id": row["id"], "split": "probe", "views": {"A": row["event"], "B": text}}
            for row, text in zip(source_rows(), PROBE_B, strict=True)]


def batches(cards, view):
    """Split matched triplets across calls and permute order independently for A and B."""
    rng = Random(f"{SEED}-{view}")
    groups = {}
    probes = []
    for card in cards:
        if card["split"] == "probe":
            probes.append(card)
        else:
            groups.setdefault(card["group"], []).append(card)
    for group in groups.values():
        rng.shuffle(group)
    for wave in zip(*groups.values(), strict=True):
        wave = list(wave)
        rng.shuffle(wave)
        for start in range(0, len(wave), 10):
            yield wave[start:start+10]
    rng.shuffle(probes)
    for start in range(0, len(probes), 10):
        yield probes[start:start+10]

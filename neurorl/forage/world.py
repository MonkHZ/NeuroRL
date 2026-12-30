"""Finite survival environment. The agent sees all five live state variables."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from statistics import fmean
from typing import NamedTuple

from ..chemistry import Appraisal, targets

ACTIONS = ("gather", "hunt", "shelter", "move")
WORLDS = ("standard", "drought", "danger")
HORIZON = 60
GAMMA = .97
EXPOSURE = (.45, 1., 0., .25)


class State(NamedTuple):
    patch: int     # grove = 0, meadow = 1
    energy: int
    health: int
    rich: int
    near: int


STATES = tuple(State(*s) for s in product(range(2), range(1, 7), range(1, 4), range(2), range(2)))
N = len(STATES)
INDEX = {s: i for i, s in enumerate(STATES)}
STARVED, KILLED = N, N + 1
STARTS = tuple(i for i, s in enumerate(STATES) if s.energy == 4 and s.health == 3)


@lru_cache(maxsize=None)
def risk(health, near):
    appraisal = Appraisal(0, 3 if near else .6, health, 0, 0, 0, 0, 0, 0)
    return appraisal.unhandled / 3, .5 + targets(appraisal).stress


MEAN_RISK = fmean(risk(h, p)[1] for h, p in product(range(1, 4), range(2)))


class Outcome(NamedTuple):
    probability: float
    dest: int
    food: int
    hit: int
    healed: int


def transitions(s, action, world="standard", *, move_stay=None):
    """Joint law over food, attack, predator and patch change, including both deaths."""
    if world not in WORLDS or action not in range(4):
        raise ValueError("Invalid world or action")
    if action == 0:
        food_chance = .88 if s.rich else .24
    elif action == 1:
        food_chance = .64 if s.patch else .49
    else:
        food_chance = 0.
    if world == "drought":
        food_chance = max(0., food_chance - .12)
    attack = ((.04, .17, 0., .04), (.28, .55, 0., .14))[s.near][action]
    attack *= (1.2 if s.patch else .8) * (1.25 if world == "danger" else 1.)
    predator = ((.16, .35, .06, .12), (.65, .80, .15, .20))[s.near][action]
    if move_stay is not None:
        # Control experiment only. Shelter protects now but no longer drives a predator off.
        if not 0 <= move_stay <= 1:
            raise ValueError("Invalid predator persistence")
        if s.near:
            predator = (.65, .80, .65, move_stay)[action]
    moved = int(action == 3)
    healed = int(action == 2 and s.health < 3)
    for found, hit in product(range(2), repeat=2):
        chance = (food_chance if found else 1-food_chance) * (attack if hit else 1-attack)
        if chance == 0:
            continue
        food = min((2, 4, 0, 0)[action] * found, 7 - s.energy)
        energy = s.energy - 1 + food
        health = s.health - hit + healed
        if health == 0 or energy == 0:
            yield Outcome(chance, KILLED if health == 0 else STARVED, food, hit, healed)
            continue
        for near, flip in product(range(2), repeat=2):
            p = chance * (predator if near else 1-predator) * (.13 if flip else .87)
            dest = State(s.patch ^ moved, energy, health, s.rich ^ moved ^ flip, near)
            yield Outcome(p, INDEX[dest], food, hit, healed)


@dataclass(frozen=True)
class Reward:
    name: str
    food: float = 1.
    safety: float = 1.
    body: bool = False
    stress: bool = False

    def value(self, s, action, outcome):
        base = .04 if outcome.dest < N else -1.
        if self.name == "survival":
            return base
        if self.name == "injury":
            return base - .20 * outcome.hit
        food = self.food if not self.body else .5 + (6-s.energy)/5
        care = self.safety if not self.body else .5 + (3-s.health)/2
        danger, scale = risk(s.health, s.near)
        exposure = self.safety if not self.stress else scale / MEAN_RISK
        return (base + food * .05 * outcome.food + care * (.15 * outcome.healed - .20 * outcome.hit)
                - .04 * exposure * danger * EXPOSURE[action])


GRID = tuple(Reward(f"fixed-{x:g}-{y:g}", x, y) for x, y in product((.5, 1., 1.5), repeat=2))
ARMS = (Reward("survival"), Reward("injury"), Reward("balanced"),
        Reward("body", body=True), Reward("stress", stress=True),
        Reward("adaptive", body=True, stress=True))


@lru_cache(maxsize=None)
def law(world="standard"):
    return tuple(tuple(tuple(transitions(s, a, world)) for a in range(4)) for s in STATES)

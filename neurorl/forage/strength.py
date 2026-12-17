"""Independent strength sweep with the original fixed controls frozen."""

from dataclasses import dataclass

from .study import OUTPUT, train_study
from .train import ONLINE
from .world import ARMS

VALIDATION = range(6100, 6116)
TEST = range(7100, 7148)
LEARNERS = (*ONLINE, "Fitted table")
BALANCED, ADAPTIVE = ARMS[2], ARMS[-1]


@dataclass(frozen=True)
class Mix:
    name: str
    alpha: float

    def value(self, state, action, outcome):
        fixed = BALANCED.value(state, action, outcome)
        dynamic = ADAPTIVE.value(state, action, outcome)
        return (1 - self.alpha) * fixed + self.alpha * dynamic


STRENGTHS = (BALANCED, Mix("25%", .25), Mix("50%", .50), Mix("75%", .75), ADAPTIVE)
VARIANTS = (*[r.name for r in STRENGTHS], "tuned", "survival", "injury")


def choose(scores):
    if set(scores) != {r.name for r in STRENGTHS}:
        raise ValueError("Expected all five strengths")
    floor = scores["balanced"][0] - .01
    eligible = [r for r in STRENGTHS if scores[r.name][0] >= floor]
    return max(eligible, key=lambda r: scores[r.name][::-1])


def run(fixed, folder=OUTPUT):
    return train_study(folder, "strength_", LEARNERS, None, VALIDATION, TEST, STRENGTHS,
                       choose, lambda learner, winner: (*STRENGTHS, fixed[learner], *ARMS[:2]),
                       ("standard",))

"""Prior from blueprint pp. 10–13. One time step is measured in seconds."""

from dataclasses import astuple, dataclass, fields
from math import exp, isfinite

APPRAISALS = {
    "novelty": (0, 3), "threat": (0, 3), "control": (0, 3),
    "pleasantness": (-3, 3), "goal_progress": (-3, 3), "approval": (-3, 3),
    "warning": (0, 3), "warmth": (0, 3), "teaching": (0, 3),
}


def require_range(name, x, low, high):
    if type(x) not in (int, float) or not isfinite(x) or not low <= x <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {x!r}")


def clip(x, low=0., high=1.):
    return min(high, max(low, x))


@dataclass(frozen=True)
class Appraisal:
    # A distilled prediction or a mean rating may be fractional.
    novelty: float
    threat: float
    control: float
    pleasantness: float
    goal_progress: float
    approval: float
    warning: float
    warmth: float
    teaching: float

    def __post_init__(self):
        for key, bounds in APPRAISALS.items():
            require_range(key, getattr(self, key), *bounds)

    @property
    def danger(self):
        return max(self.threat, .8 * self.warning)

    @property
    def unhandled(self):
        return self.danger * (1 - self.control / 4)


@dataclass(frozen=True)
class Levels:
    alarm: float = .2
    stress: float = .2
    patience: float = .5
    attention: float = .3
    bond: float = .3
    liking: float = .2

    def __post_init__(self):
        for field in fields(self):
            require_range(field.name, getattr(self, field.name), 0, 1)


CHANNELS = tuple(f.name for f in fields(Levels))
TAU = dict(zip(CHANNELS, (2, 240, 600, 10, 90, 8), strict=True))


def targets(e: Appraisal, previous_threat: float = 0.) -> Levels:
    """Instantaneous targets. previous_threat is the previous effective threat."""
    require_range("previous_threat", previous_threat, 0, 3)
    relief = max(0., previous_threat - e.danger)
    pos, neg = max(e.pleasantness, 0), max(-e.pleasantness, 0)
    praise, rebuke = max(e.approval, 0), max(-e.approval, 0)
    progress, setback = max(e.goal_progress, 0), max(-e.goal_progress, 0)
    return Levels(
        alarm=clip(.2 + .12*e.novelty + .12*e.danger + .05*rebuke + .04*neg),
        stress=clip(.2 + .15*e.unhandled + .05*neg + .03*setback
                    - .04*e.warmth - .05*relief),
        patience=clip(.5 + .04*(e.control-2) + .04*praise + .03*e.warmth
                      + .02*pos - .08*e.unhandled - .03*setback - .03*rebuke),
        attention=clip(.3 + .13*e.teaching + .07*e.novelty*(1 - e.danger/3)),
        bond=clip(.3 + .13*e.warmth + .04*praise - .04*rebuke),
        liking=clip(.2 + .08*pos + .12*relief + .04*praise + .03*progress),
    )


@dataclass(frozen=True)
class State:
    levels: Levels = Levels()
    previous_threat: float = 0.

    def step(self, e: Appraisal, dt: float = .2) -> "State":
        """Explicit Euler. Keep dt <= the fastest time constant to avoid overshoot."""
        require_range("dt", dt, 0, min(TAU.values()))
        if dt == 0:
            raise ValueError("dt must be positive")
        goal = targets(e, self.previous_threat)
        updated = Levels(*(x + dt/tau * (y-x) for x, y, tau in zip(
            astuple(self.levels), astuple(goal), TAU.values(), strict=True)))
        return State(updated, e.danger)


def settings(m: Levels) -> dict[str, float]:
    discount = .95 + .047 / (1 + exp(-8 * (m.patience - .5)))
    return {
        "discount": discount,
        "horizon": 1 / (1-discount),
        "entropy_ratio": exp(-1.5 * (m.alarm-.2) - (m.stress-.2)),
        "risk_q": clip(1 - .8 * max(0, m.stress-.2), .2),
        "sample_weight": 1 + 2 * (m.attention-.3),
        "imitation_ratio": m.bond,
    }


@dataclass(frozen=True)
class Body:
    """Normalized deficits for hunger and fatigue, intact fraction for health."""
    hunger: float
    fatigue: float
    health: float

    def __post_init__(self):
        for f in fields(self):
            require_range(f.name, getattr(self, f.name), 0, 1)

    def drive(self, n=4., m=2.):
        if not (isfinite(n) and isfinite(m) and n > m > 1):
            raise ValueError("drive requires finite exponents n > m > 1")
        return (self.hunger**n + self.fatigue**n + (1-self.health)**n)**(1/m)


def rewards(e: Appraisal, levels: Levels, before: Body, after: Body):
    """Separate raw channels and current weights for a future vector critic."""
    raw = {
        "drive": before.drive() - after.drive(),
        "liking": levels.liking - .2,
        "social": e.approval,
        "threat": -e.unhandled,
        "pain": -max(0., before.health - after.health),
        "curiosity": e.novelty * (1 - e.danger/3),
        "chronic_stress": -max(0., levels.stress - .6),
    }
    weights = dict.fromkeys(raw, 1.)
    weights.update(social=.5 + levels.bond, threat=.5 + levels.stress,
                   curiosity=1 - max(levels.stress, before.hunger))
    return raw, weights


def reflexes(e: Appraisal, levels: Levels, body: Body, *, flee, eat, look):
    """Action logit increments only. The calling policy supplies the three gains."""
    return {"move_away": flee * levels.alarm * e.danger,
            "approach_food": eat * body.hunger,
            "look_at_caregiver": look * e.teaching}

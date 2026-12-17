import math
from dataclasses import astuple, replace
import unittest

from neurorl.chemistry import Appraisal, Body, Levels, State, reflexes, rewards, settings, targets
from neurorl.pilot import TABLE, checks, replay


NEUTRAL = Appraisal(0, 0, 2, 0, 0, 0, 0, 0, 0)


class ChemistryTests(unittest.TestCase):
    def test_reference_table(self):
        rows, errors = replay()
        self.assertEqual(len(TABLE)*len(rows), 108)
        self.assertEqual(errors, [])
        self.assertEqual(len(checks(rows)), 13)
        self.assertTrue(all(checks(rows).values()))

    def test_rest(self):
        self.assertEqual(State().step(NEUTRAL), State())
        self.assertAlmostEqual(settings(Levels())["discount"], .9735)
        self.assertEqual(settings(Levels())["entropy_ratio"], 1.)

    def test_alarm_from_warning_does_not_imply_rebuke(self):
        e = replace(NEUTRAL, warning=3)
        self.assertAlmostEqual(e.danger, 2.4)
        self.assertAlmostEqual(targets(e).alarm, .488)
        self.assertAlmostEqual(targets(e).stress, .38)
        self.assertEqual(targets(e).bond, .3)
        self.assertEqual(replace(e, threat=3).danger, 3)

    def test_time_constants_and_transient_relief(self):
        e = replace(NEUTRAL, threat=3, control=0)
        state = State().step(e)
        self.assertAlmostEqual(state.levels.alarm, .2 + .36/10)
        self.assertAlmostEqual(state.levels.stress, .2 + .45/1200)
        after = state.step(NEUTRAL)
        self.assertGreater(after.levels.liking, .2)
        self.assertEqual(after.previous_threat, 0)
        self.assertLess(after.step(NEUTRAL).levels.liking, after.levels.liking)

    def test_ranges(self):
        for bad in (-1, 4, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                replace(NEUTRAL, warning=bad)
        for bad in (-1, 0, 2.1, math.nan):
            with self.assertRaises(ValueError):
                State().step(NEUTRAL, bad)
        with self.assertRaises(ValueError):
            Body(1.1, 0, 0)
        extreme = Appraisal(3, 3, 0, -3, -3, -3, 3, 0, 3)
        self.assertEqual(targets(extreme).alarm, 1)
        self.assertEqual(targets(extreme).patience, 0)
        self.assertTrue(all(0 <= x <= 1 for x in astuple(targets(extreme))))

    def test_reward_uses_pre_step_state_and_exposes_raw_channels(self):
        e = replace(NEUTRAL, threat=3, approval=2, novelty=3)
        levels = Levels(stress=.7, liking=.4)
        before, after = Body(.8, .1, 1), Body(.1, .1, .9)
        channels, weights = rewards(e, levels, before, after)
        self.assertEqual(len(channels), 7)
        self.assertEqual(channels.keys(), weights.keys())
        self.assertGreater(channels["drive"], 0)
        self.assertAlmostEqual(channels["pain"], -.1)
        self.assertAlmostEqual(channels["chronic_stress"], -.1)
        self.assertAlmostEqual(channels["liking"], .2)
        self.assertAlmostEqual(weights["curiosity"], .2)
        self.assertAlmostEqual(channels["curiosity"], 0)
        self.assertAlmostEqual(weights["social"], .8)
        self.assertAlmostEqual(weights["threat"], 1.2)

    def test_reflexes_are_fixed_action_biases(self):
        e = replace(NEUTRAL, threat=2, teaching=1)
        result = reflexes(e, Levels(), Body(.5, 0, 1), flee=2, eat=1, look=3)
        self.assertEqual(result, {"move_away": .8, "approach_food": .5, "look_at_caregiver": 3})

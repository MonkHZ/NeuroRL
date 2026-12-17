import csv
from importlib.util import find_spec
from itertools import combinations, product
from pathlib import Path
from statistics import fmean
import tempfile
import unittest

from neurorl.forage.world import (ARMS, GRID, KILLED, MEAN_RISK, N, STARTS, STARVED, STATES,
                                  WORLDS, State, law, risk, transitions)

NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np

    from neurorl import DATA
    from neurorl.forage import strength, study
    from neurorl.forage.analysis import paired, read_grid
    from neurorl.forage.encode import FAMILIES, load_kernel
    from neurorl.forage.evaluation import (PROBES, effective_actions, evaluate, population,
                                           reference, rollout, survivor_actions)
    from neurorl.forage.report import passes
    from neurorl.forage.train import batch, fitted, projection


class EnvironmentTests(unittest.TestCase):
    def test_normalized_transition_law(self):
        self.assertEqual((len(STARTS), len(set(STATES))), (8, 144))
        for world in WORLDS:
            for state in law(world):
                self.assertEqual(len(state), 4)
                for outcomes in state:
                    self.assertAlmostEqual(sum(o.probability for o in outcomes), 1.)
                    self.assertTrue(all(o.probability > 0 and 0 <= o.dest <= KILLED for o in outcomes))

    def test_late_food_rescue_and_joint_death(self):
        s = State(1, 1, 1, 1, 1)
        for world, food, hit in (("standard", .88, .336), ("drought", .76, .336),
                                 ("danger", .88, .42)):
            outcomes = list(transitions(s, 0, world))
            self.assertAlmostEqual(sum(o.probability for o in outcomes if o.dest == KILLED), hit)
            self.assertAlmostEqual(sum(o.probability for o in outcomes if o.dest == STARVED),
                                   (1-food)*(1-hit))
            live = [o for o in outcomes if o.dest < N]
            self.assertAlmostEqual(sum(o.probability for o in live), food*(1-hit))
            self.assertTrue(all(STATES[o.dest].energy == 2 for o in live))

    def test_patch_change_and_repair(self):
        s = State(0, 6, 2, 0, 1)
        self.assertEqual(max(o.food for o in transitions(s, 1)), 1)
        self.assertTrue(all(o.healed and not o.hit and STATES[o.dest].health == 3
                            for o in transitions(s, 2)))
        moves = list(transitions(s, 3))
        self.assertTrue(all(STATES[o.dest].patch == 1 and STATES[o.dest].energy == 5 for o in moves))
        self.assertAlmostEqual(sum(o.probability for o in moves if STATES[o.dest].rich), .87)
        self.assertAlmostEqual(sum(o.probability for o in moves if STATES[o.dest].near), .20)

    def test_reward_components(self):
        balanced, body, stress, adaptive = ARMS[2:]
        self.assertAlmostEqual(fmean(risk(s.health, s.near)[1]/MEAN_RISK for s in STATES), 1)
        for s, a in product(STATES, range(4)):
            o = next(transitions(s, a))
            b, h, t, both = [arm.value(s, a, o) for arm in (balanced, body, stress, adaptive)]
            self.assertAlmostEqual(h + t - b, both)
            self.assertAlmostEqual(GRID[4].value(s, a, o), b)
        s = State(0, 2, 1, 0, 1)
        o = next(transitions(s, 2))
        self.assertGreater(body.value(s, 2, o), balanced.value(s, 2, o))


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for the foraging benchmark")
class PolicyTests(unittest.TestCase):
    def test_one_factor_at_a_time(self):
        for (left, right), count, attr in zip(PROBES.values(), (24, 48, 72), (1, 2, 4), strict=True):
            self.assertEqual(len(left), count)
            for i, j in zip(left, right, strict=True):
                self.assertEqual([k for k in range(5) if STATES[i][k] != STATES[j][k]], [attr])

    def test_constant_and_non_surviving_policies(self):
        self.assertAlmostEqual(effective_actions(np.ones(4)/4), 4.)
        shelter = np.full(N, 2)
        m = evaluate(shelter, "standard")
        self.assertEqual((m["switch"], m["viable2"], m["survival"]), (0, 0, 0))
        self.assertAlmostEqual(m["turns"], 4.)
        self.assertAlmostEqual(m["starvation"], 1.)
        self.assertAlmostEqual(m["effective"], 1.)
        self.assertIsNone(survivor_actions(shelter))
        self.assertAlmostEqual(survivor_actions(np.zeros(N, dtype=int)), 1.)
        for bad in ([0], [-1]*N, [4]*N, [.2]*N):
            with self.assertRaises(ValueError):
                evaluate(bad, "standard")

    def test_survivor_weights_against_direct_enumeration(self):
        policy = np.array([int(s.near) + int(s.health < 3) for s in STATES])
        counts = np.zeros(4)
        for i in STARTS:
            for x in law()[i][policy[i]]:
                if x.dest >= N:
                    continue
                j = x.dest
                for y in law()[j][policy[j]]:
                    if y.dest >= N:
                        continue
                    k = y.dest
                    for z in law()[k][policy[k]]:
                        if z.dest < N:
                            for a in policy[[i, j, k]]:
                                counts[a] += x.probability*y.probability*z.probability
        self.assertAlmostEqual(survivor_actions(policy, 3), effective_actions(counts/counts.sum()))

    def test_optimal_continuation_and_switch_bounds(self):
        for world in WORLDS:
            oracle = reference(world)
            p = population(world)[0][:, :, :N]
            np.testing.assert_allclose(reference(world, 1), p.sum(axis=2))
            np.testing.assert_allclose(oracle, p @ reference(world, 29).max(axis=1))
            m = evaluate(oracle.argmax(axis=1), world)
            self.assertAlmostEqual(m["switch"], m["viable1"])
            m = evaluate(np.arange(N) % 4, world)
            self.assertTrue(0 <= m["viable1"] <= m["viable2"] <= m["viable5"] <= m["switch"] <= 1)
            self.assertAlmostEqual(m["survival"] + m["starvation"] + m["injuries"], 1.)
            self.assertLessEqual(rollout(oracle.argmax(axis=1), world, 30)["survival"],
                                 oracle[list(STARTS)].max(axis=1).mean() + 1e-12)

    def test_shared_batch_and_ridge(self):
        p, rewards = batch(55, ARMS)
        other, reverse = batch(55, ARMS[::-1])
        np.testing.assert_array_equal(p, other)
        np.testing.assert_allclose(rewards, reverse[:, ::-1])
        np.testing.assert_array_equal(fitted((p, rewards), iterations=1),
                                      rewards.reshape(N, 4, -1).argmax(axis=1).T)
        x = np.random.default_rng(5).normal(size=(N, 8))
        design = np.c_[x, np.ones(N)]
        direct = design @ np.linalg.solve(design.T @ design + .05*np.eye(9), design.T)
        np.testing.assert_allclose(projection(x @ x.T), direct, atol=1e-10)
        for family in FAMILIES:
            self.assertEqual(load_kernel(family).shape, (N, N))

    def test_selection_and_intervals(self):
        for a, b in combinations((study.TEST, study.VALIDATION, strength.TEST, strength.VALIDATION), 2):
            self.assertFalse(set(a).intersection(b))
        scores = {r.name: (.8, .1) for r in GRID}
        scores[GRID[1].name] = (.75, .9)
        scores[GRID[2].name] = (.78, .3)
        self.assertEqual(study.choose_fixed(scores), GRID[2])
        scores = {r.name: (.8, .1) for r in strength.STRENGTHS}
        scores["25%"] = (.78, .9)
        self.assertEqual(strength.choose(scores), strength.BALANCED)
        scores["50%"] = (.795, .3)
        self.assertEqual(strength.choose(scores).name, "50%")
        self.assertEqual(paired([1]*24, [0]*24), (1, 1, 1))
        self.assertFalse(passes((1, .1, 2), (0, -3, 3)))
        self.assertFalse(passes((1, 0, 2), (0, -1, 1)))
        self.assertTrue(passes((1, .1, 2), (0, -2.99, 3)))
        with self.assertRaises(ValueError):
            paired([1]*23, [0]*24)

    def test_duplicate_and_missing_pairs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.csv"
            for data in ("1\n1\n", "2\n", "1\n3\n"):
                path.write_text("seed\n" + data, encoding="utf8")
                with self.assertRaises(ValueError):
                    read_grid(path, ("seed",), ([1, 2],))

    def test_training_matches_recorded_decisions(self):
        for prefix, seed, learners, arm in (("", study.TEST[0], study.LEARNERS, ARMS[-1]),
                                            ("strength_", strength.TEST[0], strength.LEARNERS,
                                             strength.STRENGTHS[1])):
            with (study.OUTPUT / f"{prefix}policies.csv").open(encoding="utf8") as f:
                saved = {r["learner"]: r["decisions"] for r in csv.DictReader(f)
                         if int(r["seed"]) == seed and r["arm"] == arm.name}
            for learner in learners:
                _, _, policy = next(study.policies(learner, [seed], (arm,), DATA / "forage"))
                self.assertEqual("".join(map(str, policy)), saved[learner])

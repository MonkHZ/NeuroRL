from importlib.util import find_spec
import unittest

NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np

    from neurorl.forage import strategies, stress, timing
    from neurorl.forage.world import N, WORLDS


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for stress timing tests")
class StressTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.policies = timing.verified_policies()
        cls.seed = timing.TEST.start

    def test_fresh_seeds_and_calibration(self):
        old = set(stress.SEEDS) | set(strategies.SEEDS)
        self.assertFalse(set(timing.TEST) & (old | set(timing.VALIDATION)))
        self.assertFalse(set(timing.VALIDATION) & old)
        self.assertEqual(self.c, .025)
        trained = timing.constant_policies(self.seed, [0, self.c])
        reference = stress.learn(self.seed)
        np.testing.assert_array_equal(trained[0], reference[1])
        np.testing.assert_array_equal(trained[1], self.policies[self.seed, "constant"])
        np.testing.assert_array_equal(reference[3], self.policies[self.seed, "memory"])

    def test_load_redistribution(self):
        original = np.random.default_rng(1).random(stress.SIZE)
        fractions = np.array([0., .2, .1, .7])
        result = timing.distribute(original, fractions).reshape(stress.LEVELS, N)
        np.testing.assert_allclose(result.sum(axis=0), original.reshape(stress.LEVELS, N).sum(axis=0))
        np.testing.assert_allclose(result.sum(axis=1), fractions * original.sum())

    def test_exact_readouts_and_physical_law(self):
        p = self.policies[self.seed, "memory"]
        for world in WORLDS:
            cases = timing.readouts(p, world, None)
            expected = stress.rollout(p, world)
            for k in ("survival", "starvation", "injuries"):
                self.assertAlmostEqual(expected[k], cases["true"][k])
            self.assertAlmostEqual(stress.rollout(np.tile(p[:N], 4), world)["survival"],
                                   cases["zero"]["survival"])
            for stats in cases.values():
                total = sum(stats[k] for k in ("survival", "starvation", "injuries"))
                self.assertAlmostEqual(total, 1.)
                self.assertGreaterEqual(stats["delay"], 0.)
                self.assertLess(stats["delay"], 60.)
            _, profile = timing.measure(p, world)
            _, shuffled = timing.measure(p, world, shuffle=profile)
            np.testing.assert_allclose(profile, shuffled, atol=1e-12)

    def test_shuffling_cannot_change_constant_policy(self):
        p = self.policies[self.seed, "constant"]
        actual, profile = timing.measure(p, "standard", self.c)
        shuffled, _ = timing.measure(p, "standard", self.c, shuffle=profile)
        for k in actual:
            self.assertAlmostEqual(actual[k], shuffled[k])
        changed = p.copy()
        changed[N] = (changed[N]+1) % 4
        with self.assertRaises(ValueError):
            timing.readouts(changed, "standard", self.c)

    def test_recovery_counts_only_live_quiet_nonfeeding_turns(self):
        gather = np.zeros(stress.SIZE, dtype=int)
        shelter = np.full(stress.SIZE, 2, dtype=int)
        dead, profile = timing.measure(shelter, "standard")
        self.assertEqual(dead["survival"], 0.)
        np.testing.assert_allclose(profile.sum(axis=1), 1.)
        shelter[np.tile([s.energy <= 2 for s in stress.STATES], 4)] = 0
        self.assertEqual(timing.measure(gather, "standard")[0]["delay"], 0.)
        self.assertGreater(timing.measure(shelter, "standard")[0]["delay"], 0.)

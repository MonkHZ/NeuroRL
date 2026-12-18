"""Counterfactuals, state bookkeeping, strategy safeguards and reproduction checks."""

from importlib.util import find_spec
import unittest

NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np

    from neurorl.forage import meals, recovery as r, stress, timing, window
    from neurorl.forage.train import batch
    from neurorl.forage.world import ARMS, INDEX, N, STARTS, STATES, State, WORLDS, law


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for recovery tests")
class MealTests(unittest.TestCase):
    def test_one_off_intervention_matches_direct_recursion(self):
        # At two turns a changed action can only occur after the first transition.
        p = np.zeros(stress.SIZE, dtype=int)
        p[N:] = 2
        weights, gains, true, zero = meals.diagnose(p, horizon=2)
        self.assertAlmostEqual(true, 1.)
        self.assertAlmostEqual(zero, 1.)
        self.assertAlmostEqual(gains[1].sum(), 0.)
        # Independently propagate live and terminal paths with an override budget.
        from functools import lru_cache

        @lru_cache(None)
        def recurse(i, load, steps, override):
            if steps == 0:
                return 1.
            action = p[i + N*load]
            if override and action == 2:
                action, override = 0, False
            return sum(o.probability * recurse(o.dest, stress.next_load(load, STATES[i], action,
                       STATES[o.dest]), steps-1, override) for o in law()[i][action] if o.dest < N)

        weights, gains, true, zero = meals.diagnose(p, horizon=6)
        base, forced = [np.mean([recurse(i, 0, 6, flag) for i in STARTS]) for flag in (False, True)]
        self.assertAlmostEqual(true, base)
        self.assertAlmostEqual(true - gains[2].sum(), forced)
        np.testing.assert_array_equal(weights[1], weights[2])
        self.assertLessEqual(weights[2].sum(), 1. + 1e-10)

    def test_decomposition_recovers_both_outcomes(self):
        _, policies = timing.verified_policies()
        for seed in timing.TEST[:3]:
            p = policies[seed, "memory"]
            m, changes, actual, calm = meals.diagnose(p)
            baseline = stress.rollout(p, "standard")
            alt = stress.rollout(np.tile(p[:N], 4), "standard")
            self.assertAlmostEqual(actual, baseline["survival"])
            self.assertAlmostEqual(calm, alt["survival"])
            for j, k in enumerate(("starvation", "injuries")):
                self.assertAlmostEqual(changes[0, :, j].sum(), alt[k]-baseline[k])
            self.assertAlmostEqual(m[2].sum(), r.evaluate(p, "normal", "standard")["skip"])
            self.assertLessEqual(m[2].sum(), m[1].sum()+1e-10)


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for recovery tests")
class RecoveryTests(unittest.TestCase):
    def test_transition_mass_and_physical_state(self):
        for world in WORLDS:
            p = r.population(world)[0][:, :, :N].sum(axis=2).ravel()
            for mode in ("normal", "fast", "scarce", "curiosity", "frustration"):
                i, j, prob = r.graph(mode, world)
                self.assertTrue(np.all((0 <= j) & (j < r.size(mode))))
                mass = np.bincount(i, prob, minlength=r.size(mode)*4)
                np.testing.assert_allclose(mass, np.tile(p, r.size(mode)//N))
                if world == "standard":
                    np.testing.assert_array_equal(r.table(mode)[i//4, i % 4, j % N], j)

    def test_quiet_recovery_preserves_injury_and_active_threat(self):
        normal, fast, scarce = [r.table(mode) for mode in ("normal", "fast", "scarce")]
        s = State(0, 4, 3, 1, 1)
        current = INDEX[s] + 3*N
        safe = INDEX[State(0, 5, 3, 1, 0)]
        self.assertEqual(normal[current, 0, safe], safe+2*N)
        self.assertEqual(fast[current, 0, safe], safe)
        self.assertEqual(scarce[current, 0, safe], safe+2*N)
        lean = INDEX[State(0, 5, 3, 0, 0)]
        self.assertEqual(scarce[current, 0, lean], lean)
        for after in (State(0, 5, 2, 1, 0), State(0, 5, 3, 1, 1)):
            d = INDEX[after]
            self.assertEqual(fast[current, 0, d], d+3*N)

    def test_failure_memory_and_novelty(self):
        s = INDEX[State(0, 4, 3, 1, 0)]
        fail = INDEX[State(0, 3, 3, 1, 0)]
        q = r.table("frustration")
        self.assertEqual(q[s, 0, fail], fail+stress.SIZE)
        self.assertEqual(q[s, 1, fail], fail+2*stress.SIZE)
        self.assertEqual(q[s+stress.SIZE, 2, fail], fail)
        _, cost = r.bonus("frustration")
        np.testing.assert_array_equal(cost.reshape(-1, 4)[s+stress.SIZE], [.045, 0, 0, 0])
        np.testing.assert_array_equal(cost.reshape(-1, 4)[s+2*stress.SIZE], [0, .045, 0, 0])
        dest = INDEX[State(1, 3, 3, 0, 0)]
        self.assertEqual(r.table("curiosity")[s, 3, dest], dest+stress.SIZE)
        src, j, _ = r.graph("curiosity")
        gain, _ = r.bonus("curiosity")
        self.assertAlmostEqual(gain[(src == 4*s+3) & (j % N == dest)].item(), .08)
        self.assertTrue(np.all(gain[src >= stress.SIZE*4] == 0))

    def test_relief_and_liking(self):
        for arm in ("relief", "liking"):
            src, dst, _ = r.graph("fast")
            gain, _ = r.bonus(arm)
            self.assertGreater(gain.max(), 0)
            i = r.PHYSICAL[src//4 % N]
            j = r.PHYSICAL[dst % N]
            if arm == "relief":
                self.assertTrue(np.all((i[gain>0, 4] == 1) & (j[gain>0, 4] == 0)))
                self.assertTrue(np.all(j[gain>0, 2] >= i[gain>0, 2]))
            else:
                self.assertTrue(np.all(gain[i[:, 1] == 6] == 0))
                self.assertTrue(np.all(gain[src % 4 >= 2] == 0))

    def test_augmented_state_does_not_change_control(self):
        seed = r.SEEDS.start
        p, returns = batch(seed, (ARMS[-1], ARMS[0]))
        base = r.learn("retrained", p, returns[:, 0])
        for arm in ("frustration", "curiosity"):
            # If action ignores the flag, both evaluation and simulation reduce to fast recovery.
            full = np.tile(base, r.FLAGS[arm])
            a = r.evaluate(base, "fast", "standard")
            b = r.evaluate(full, arm, "standard")
            for k in a:
                self.assertAlmostEqual(a[k], b[k])
            x = r.simulate([base], seed, trials=64, memory=r.table("fast"))
            y = r.simulate([full], seed, trials=64, memory=r.table(arm))
            for u, v in zip(x, y, strict=True):
                np.testing.assert_array_equal(u, v)

    def test_training_replays_saved_policies(self):
        seed = r.SEEDS.start
        frozen = r.load()
        current = r.policies(seed)
        np.testing.assert_array_equal(current["memory"], timing.memory_policy(seed))
        for arm in r.ARMS_TEST:
            np.testing.assert_array_equal(current[arm], frozen[seed, arm])
        self.assertFalse(set(r.SEEDS) & (set(window.SEEDS) | set(timing.TEST)))

    def test_override_never_changes_a_disallowed_choice(self):
        policy = np.repeat(np.arange(4), N)
        for a in ("quiet", "near", "both"):
            out = window.adapt(policy, a)
            for i, s in enumerate(STATES):
                allow = s.rich and s.energy <= 4 and s.health >= 2 and (a == "both" or
                        (a == "near" and s.near) or (a == "quiet" and not s.near))
                self.assertEqual(out[i+2*N], 0 if allow else 2)
        np.testing.assert_array_equal(window.adapt(policy, "fast"), policy)

    def test_decision_uses_all_three_lower_bounds(self):
        def passes(*lower):
            return r.passes([dict(arm="fast", control="memory", world="standard", metric=k, low=v)
                             for k, v in zip(("survival", "diversity", "stable"), lower, strict=True)])
        self.assertTrue(passes(.0001, -.009, -.004))
        self.assertFalse(passes(0., .05, .04))
        self.assertFalse(passes(.01, -.01, .04))
        self.assertFalse(passes(.01, .05, -.005))

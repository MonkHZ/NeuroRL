"""Checks on strategy counts, survival matching and the stress mechanism."""

from importlib.util import find_spec
import unittest

NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np

    from neurorl.forage import strategies as st, stress
    from neurorl.forage.evaluation import rollout
    from neurorl.forage.train import batch, fitted, online
    from neurorl.forage.world import ARMS, GRID, N, STATES, State


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for strategy tests")
class StrategyTests(unittest.TestCase):
    def test_categories_and_boundaries(self):
        counts = [[10, 0, 0, 4], [9, 1, 1, 2], [6, 4, 2, 1], [0, 4, 3, 1],
                  [2, 0, 0, 0], [0, 0, 3, 3]]
        np.testing.assert_array_equal(st.categories(counts), [0, 5, 9, 10, 3, 13])
        np.testing.assert_array_equal(st.categories([[19, 1, 1, 3], [7, 3, 3, 1]], True), [5, 9])

    def test_pair_counts_with_and_without_persistence(self):
        x, y = [20, 0, 0, 10], [0, 20, 10, 0]
        scores = st.path_scores(np.array([[x, x, y, y], [x, x, y, x]]))
        self.assertAlmostEqual(scores["retained"], .75)
        self.assertAlmostEqual(scores["stable"], 2/6)
        self.assertAlmostEqual(scores["diversity"], 5/6)
        self.assertEqual(st.disagreement(np.array([0, 0, 0])), 0.)
        with self.assertRaises(ValueError):
            st.disagreement([1])

    def test_continuous_distance_against_enumeration(self):
        actions = np.array([[[20, 0, 0, 10], [0, 20, 10, 0], [2, 10, 10, 8]]]*2)
        shares = actions.sum(axis=0) / 60
        distance = np.mean([np.sum((x-y)**2) for i, x in enumerate(shares) for y in shares[:i]])
        self.assertAlmostEqual(st.path_scores(actions)["distance"], distance)

    def test_equal_mass_in_each_band(self):
        a = np.array([.79, .8, .801, .805, .810, 1.])
        b = np.array([.78, .804, .805, .809, .816, 1.])
        mass, w = st.matching(a, b, .005)
        self.assertEqual(mass, 3)
        np.testing.assert_allclose(w[0], np.array([0, .5, .5, 1, 0, 1])/3)
        np.testing.assert_allclose(w[1], np.array([0, 1, .5, .5, 0, 1])/3)
        self.assertLess(abs(w[0] @ a - w[1] @ b), .005)
        with self.assertRaises(ValueError):
            st.matching(np.array([.81]), np.array([.91]), .005)

    def test_simulation_and_exact_survival(self):
        policy = st.load_policies()[st.SEEDS.start, "adaptive"][0]
        counts, live = st.simulate([policy, policy, np.full(N, 2)], 1001, trials=1024)
        np.testing.assert_array_equal(counts[:, 0], counts[:, 1])
        self.assertFalse(live[2].any())
        np.testing.assert_array_equal(counts.sum(axis=-1), 30)
        self.assertLess(abs(live[0].mean() - rollout(policy)["survival"]), .02)

    def test_trained_reward_identity(self):
        self.assertEqual(st.REWARDS["tuned"].name, "fixed-0.5-1")
        self.assertFalse(set(st.SEEDS).intersection(stress.SEEDS))
        records = st.load_policies()
        for name, reward in st.REWARDS.items():
            trained = online("Q-learning", st.SEEDS.start, reward)
            np.testing.assert_array_equal(records[st.SEEDS.start, name][0], trained)


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for stress tests")
class StressTests(unittest.TestCase):
    def test_accumulation_recovery_and_bounds(self):
        exposed = State(0, 4, 2, 1, 1)
        quiet = exposed._replace(near=0)
        hit = quiet._replace(health=1)
        self.assertEqual(stress.next_load(0, exposed, 0, hit), 2)
        self.assertEqual(stress.next_load(2, exposed, 0, hit), 3)
        self.assertEqual(stress.next_load(2, exposed, 0, exposed), 3)
        self.assertEqual(stress.next_load(1, quiet, 0, exposed), 1)
        self.assertEqual(stress.next_load(3, exposed, 0, quiet), 2)
        self.assertEqual(stress.next_load(3, exposed, 2, quiet), 1)
        self.assertEqual(stress.next_load(0, quiet, 2, quiet), 0)

    def test_alarm_room_and_example(self):
        s = State(1, 2, 2, 0, 1)
        np.testing.assert_allclose(stress.extra_cost(s, 0, 3), [0, .018, .0315, .045, .09])
        np.testing.assert_allclose(stress.extra_cost(s._replace(energy=1), 0, 3)[:4], 0)
        np.testing.assert_allclose(stress.extra_cost(s, 2, 3), 0)
        from neurorl.forage.world import transitions
        for energy, target in [(2, .16003), (5, .10003)]:
            state = s._replace(energy=energy)
            out = next(o for o in transitions(state, 0) if o.food == 2 and not o.hit)
            self.assertAlmostEqual(ARMS[-1].value(state, 0, out), target, places=5)
            self.assertAlmostEqual(GRID[1].value(state, 0, out), .081)

    def test_fitted_control_is_invariant_to_extra_state(self):
        seed = stress.SEEDS.start
        policies = stress.learn(seed)
        original = fitted(batch(seed, (ARMS[-1],)))[0]
        np.testing.assert_array_equal(policies[0], np.tile(original, 4))
        recorded = stress.read_frozen()
        for name, policy in zip(stress.VARIANTS, policies, strict=True):
            np.testing.assert_array_equal(recorded[seed, name], policy)
        for arm in policies[:3]:
            np.testing.assert_array_equal(arm.reshape(4, N), np.tile(arm[:N], (4, 1)))
        for world in stress.WORLDS:
            plain = rollout(original, world)
            expanded = stress.rollout(policies[0], world)
            for key in ("survival", "starvation", "injuries"):
                self.assertAlmostEqual(plain[key], expanded[key])

    def test_memory_paths_and_readout(self):
        records = stress.read_frozen()
        policy = records[stress.SEEDS.start, "memory"]
        _, live = st.simulate([policy], 1020, trials=1024, memory=stress.memory_table())
        self.assertLess(abs(live.mean() - stress.rollout(policy, "standard")["survival"]), .02)
        # Reachable quiet grove probe used in the reward guide.
        i = STATES.index(State(0, 4, 2, 1, 0))
        self.assertEqual(sum(records[s, "memory"][i] == 0 for s in stress.SEEDS), 18)
        self.assertTrue(all(records[s, "memory"][i + 2*N] == 2 for s in stress.SEEDS))

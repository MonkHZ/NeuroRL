"""Check the experiment independently of Colab access. No policy fitting in replay."""

import csv
import hashlib
from importlib.util import find_spec
import json
import unittest

from tools.build_control_notebook import NOTEBOOK, build, training_source

NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np

    from neurorl.forage import control as c
    from neurorl.forage.control_train import PROBE_STARTS, TRAIN_STAY
    from neurorl.forage.stress import next_load
    from neurorl.forage.world import HORIZON, N, STARTS, STATES, transitions


class NotebookTests(unittest.TestCase):
    def test_notebook_and_training_receipt(self):
        self.assertEqual(json.loads(NOTEBOOK.read_text(encoding="utf8")), build())
        receipt = NOTEBOOK.parents[1]/"results/control/runtime.json"
        meta = json.loads(receipt.read_text(encoding="utf8"))
        self.assertEqual(meta["source_sha256"], hashlib.sha256(training_source().encode()).hexdigest())
        self.assertEqual(meta["seeds"], 96)


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for control evaluation")
class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.learned = c.load()
        cls.example = cls.learned[c.SEEDS.start]

    def test_experimental_manipulation_and_paired_probes(self):
        for i in PROBE_STARTS:
            for stay in (*TRAIN_STAY, *c.TEST_STAY.values()):
                clear = []
                for a in range(4):
                    outcomes = tuple(transitions(STATES[i], a, move_stay=stay))
                    self.assertAlmostEqual(sum(o.probability for o in outcomes), 1.)
                    self.assertTrue(all(o.dest < N for o in outcomes))
                    clear.append(sum(o.probability for o in outcomes if not STATES[o.dest].near))
                self.assertAlmostEqual(clear[3] - clear[0], .65 - stay)
                self.assertAlmostEqual(clear[2], clear[0])
        for s in STATES:
            for a in range(4):
                if not s.near or a != 3:
                    self.assertEqual(list(transitions(s, a, move_stay=.2)),
                                     list(transitions(s, a, move_stay=.5)))
        with self.assertRaises(ValueError):
            list(transitions(STATES[0], 0, move_stay=-1))

    def test_estimate_sign_prefix_and_gate_limits(self):
        bits = "10"*4 + "01"*60
        self.assertEqual(c.estimate(bits, 4), 1.)
        self.assertEqual(c.estimate(bits), -.875)
        with self.assertRaises(ValueError):
            c.estimate("1"*127)
        for bound, name in ((-1, "low"), (1, "high")):
            np.testing.assert_array_equal(c.gate(self.example, bound), self.example[name] > 0)
        tie = dict(anchors=(0., 1.), low=np.array([-1.]), high=np.array([1.]))
        self.assertFalse(c.gate(tie, .5)[0])

    def test_blind_and_stale_do_not_see_test_condition(self):
        for entry in self.learned.values():
            lo, _ = c.policies(entry, "low")
            hi, _ = c.policies(entry, "high")
            for i in (0, 1):
                np.testing.assert_array_equal(lo["stale"][i], hi["informed"][i])
                for name in ("blind", "memory", "fast", "meal", "fixed", "survival", "zero"):
                    np.testing.assert_array_equal(lo[name][i], hi[name][i])
            for a, kept, _ in lo.values():
                self.assertTrue(np.all(kept % N == c.PHYS))
                self.assertTrue(np.all((kept < N) | (kept == c.INDEX4)))

    def test_reset_changes_carryover_and_preserves_new_injury(self):
        s = PROBE_STARTS[0]
        source = s + 3*N
        for reset in (True, False):
            retained = c.PHYS if reset else c.INDEX4
            p, target = c.kernel((np.zeros(c.SIZE, dtype=int), retained, False), .5)
            injured = [dest for dest, mass in zip(target[source], p[source], strict=True)
                       if mass and STATES[dest % N].health < 3]
            self.assertTrue(injured)
            self.assertEqual(set(i//N for i in injured), {2 if reset else 3})

    def test_exact_matches_independent_backward_survival(self):
        arms, _ = c.policies(self.example, "high")
        for name in ("informed", "fast", "meal", "zero"):
            a, retained, fast = arms[name]
            src, dest, prob = [], [], []
            for i, action in enumerate(a):
                s = STATES[i % N]
                for outcome in transitions(s, int(action), move_stay=.2):
                    if outcome.dest >= N:
                        continue
                    after = STATES[outcome.dest]
                    z = next_load(retained[i]//N, s, action, after)
                    if fast and not after.near and not outcome.hit:
                        z = 0
                    src.append(i)
                    dest.append(z*N+outcome.dest)
                    prob.append(outcome.probability)
            v = np.ones(c.SIZE)
            for _ in range(HORIZON):
                v = np.bincount(src, weights=prob*v[dest], minlength=c.SIZE)
            scores, _ = c.exact(arms[name], .2, detail=True)
            self.assertAlmostEqual(scores["survival"], v[list(STARTS)].mean())

    def test_simulation_matches_physical_draws(self):
        arms, _ = c.policies(self.example, "low")
        counts, live = c.simulate(arms, .50, c.SEEDS.start, trials=6)
        rng = np.random.default_rng(c.SEEDS.start+600000)
        draws = rng.random((HORIZON, len(STARTS), 6))
        for i, arm in enumerate(c.ARMS):
            actions, retained, fast = arms[arm]
            for j, start in enumerate(STARTS):
                k, path = start, np.zeros((2, 4), dtype=int)
                for t in range(HORIZON):
                    s, a = STATES[k % N], actions[k]
                    path[t//30, a] += 1
                    outcomes = list(transitions(s, int(a), move_stay=.50))
                    cuts = np.cumsum([o.probability for o in outcomes])
                    o = outcomes[np.searchsorted(cuts, draws[t, j, 0], side="right")]
                    if o.dest >= N:
                        break
                    after = STATES[o.dest]
                    z = next_load(retained[k]//N, s, a, after)
                    k = o.dest + N*(0 if fast and not after.near and not o.hit else z)
                self.assertEqual(live[i, j, 0], o.dest < N)
                if live[i, j, 0]:
                    np.testing.assert_array_equal(counts[:, i, j, 0], path)

    def test_results_cover_all_cells_and_probability_is_conserved(self):
        with (c.FOLDER/"scores.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        keys = [(int(r["seed"]), r["condition"], r["arm"]) for r in rows]
        self.assertEqual(keys, [(s, setting, a) for s in c.SEEDS for setting in c.TEST_STAY
                                for a in c.ARMS])
        for row in rows:
            self.assertAlmostEqual(sum(float(row[k]) for k in ("survival", "starvation", "injury")), 1.)
            self.assertLessEqual(float(row["stable"]), 1.)

"""Independent checks on route evidence, unannounced switches and the matched comparisons."""

import csv
import hashlib
from importlib.util import find_spec
import json
import unittest

from tools.build_routes_notebook import NOTEBOOK, build, training_source

NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np

    from neurorl.forage import routes as r, routes_train as train
    from neurorl.forage.stress import next_load
    from neurorl.forage.world import HORIZON, N, STARTS, STATES


class RouteNotebookTests(unittest.TestCase):
    def test_figure_matches_saved_intervals(self):
        from tools.plot_routes import FOLDER, render
        from xml.etree import ElementTree
        figure = (FOLDER/"comparison.svg").read_text(encoding="utf8")
        self.assertEqual(figure, render())
        ElementTree.fromstring(figure)

    def test_embedded_source_matches_colab_training(self):
        self.assertEqual(json.loads(NOTEBOOK.read_text(encoding="utf8")), build())
        path = NOTEBOOK.parents[1]/"results/routes/runtime.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(meta["source_sha256"], hashlib.sha256(training_source().encode()).hexdigest())
        self.assertEqual(meta["seeds"], 104)


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for route tests")
class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = r.load()
        cls.example = cls.records[train.VALIDATION.start]

    def test_physics_and_training_anchors(self):
        p, d, _ = train.physics()
        prob, dependent, src, dst, slot, _ = train.design()
        np.testing.assert_allclose(prob.sum(axis=1), 1)
        mass = np.bincount(src, prob.ravel()[slot], minlength=train.ALL*5)
        physical = (prob*(np.tile(d, (3, 1)) < N)).sum(axis=1)
        np.testing.assert_allclose(mass, np.repeat(physical.reshape(3, 1, -1), 4, axis=1).ravel())
        self.assertLess(dst.max(), train.ALL)
        for i, s in enumerate(STATES):
            self.assertLess(p[i*5+4, 1], p[i*5+3, 1])
            self.assertGreater(p[i*5+3, 3], p[i*5+4, 3])
            for a in (3, 4):
                self.assertEqual(dependent[i*5+a], bool(s.near))
                for j in d[i*5+a]:
                    if j < N:
                        self.assertEqual(STATES[j].patch, 1-s.patch)
                        self.assertEqual(STATES[j].energy, s.energy-1)
        self.assertAlmostEqual(train.training_chance(1, 3), .73232)
        self.assertAlmostEqual(train.training_chance(1, 4), .26768)
        self.assertAlmostEqual(train.training_chance(0, 3), .5)

    def test_only_a_near_crossing_can_update_evidence(self):
        quiet, near = STATES[0], STATES[1]
        for a in range(5):
            for cue in range(3):
                for final in (0, 1):
                    self.assertEqual(train.crossing_evidence(cue, quiet, a, final), cue)
                    if a < 3:
                        self.assertEqual(train.crossing_evidence(cue, near, a, final), cue)
        self.assertEqual(train.crossing_evidence(0, near, 3, 0), 1)
        self.assertEqual(train.crossing_evidence(0, near, 3, 1), 2)
        self.assertEqual(train.crossing_evidence(0, near, 4, 0), 2)
        self.assertEqual(train.crossing_evidence(0, near, 4, 1), 1)

    def test_exposure_permissions_are_respected(self):
        for record in self.records.values():
            a, reset = r.policies(record)
            for i in (0, 4, 5, 7):
                self.assertTrue(np.all(a[i].reshape(3, r.SIZE) == a[i, :r.SIZE]))
            for i in (0, 2):
                self.assertTrue(np.all(reset[i].reshape(3, r.SIZE) == reset[i, :r.SIZE]))
            wide, gate = r.restricted(record)
            np.testing.assert_array_equal(wide[:4], a[:4])
            np.testing.assert_array_equal(gate[-2:], reset[[0, 0]])
            for rule in wide[-2:]:
                changed = rule != a[0]
                self.assertTrue(np.all(rule[changed] >= 3))
                self.assertTrue(np.all(a[0, changed] >= 3))
                self.assertTrue(np.all(np.where(changed)[0] % 2 == 1))

    def test_changes_unannounced_for_all_real_arms(self):
        first, flips, _ = r.schedule(991, 128, "switch")
        self.assertTrue(np.all((flips[0] >= 14) & (flips[0] <= 23)))
        self.assertTrue(np.all((flips[1] >= 35) & (flips[1] <= 46)))
        self.assertTrue(np.all((first.reshape(8, 128) == 1).sum(axis=1) == 64))
        switched = r.simulate(self.example, 991, "switch", 128)[0]
        static = r.simulate(self.example, 991, "constant", 128)[0]
        # Includes the switch turn itself. Only outcomes after acting can reveal a change.
        unchanged = np.arange(HORIZON)[:, None] < flips[0][None, :]
        self.assertTrue(np.all((switched[:, :-1] == static[:, :-1]) | ~unchanged[:, None, :]))

    def test_scalar_replay_of_a_paired_path(self):
        seed, trials = 515, 16
        initial, flips, rng = r.schedule(seed, trials, "switch")
        draws = rng.random((HORIZON, 4, len(initial)))
        prob, dest, _ = train.physics()
        for follow in (False, True):
            a, reset = (r.restricted if follow else r.policies)(self.example)
            history, final, _, _, _, _ = r.simulate(self.example, seed, "switch", trials, follow)
            for i in range(len(a)):
                for path in (4, 13, 31, 61):
                    current, cue, z = STARTS[path//trials], 0, 0
                    truth = initial[path]
                    for t in range(HORIZON):
                        if t+1 in flips[:, path]:
                            truth = 3-truth
                        if not follow and r.ARMS[i] == "perfect":
                            cue = truth
                        idx = cue*r.SIZE + z*N + current
                        s = STATES[current]
                        action = int(a[i, idx])
                        self.assertEqual(history[t, i, path], action)
                        if reset[i, idx]:
                            z = 0
                        row = current*5 + action
                        probabilities = prob[row].copy()
                        if s.near and action >= 3:
                            probabilities[2] = .06 if action == truth+2 else .94
                        b = tuple(map(int, draws[t, :, path] < probabilities))
                        current = dest[row, sum(v*2**(3-k) for k, v in enumerate(b))]
                        if current >= N:
                            break
                        after = STATES[current]
                        z = next_load(z, s, action, after)
                        if not follow and i == r.FAST and not b[1] and not b[2]:
                            z = 0
                        cue = train.crossing_evidence(cue, s, action, after.near)
                    self.assertEqual(current, final[i, path])

    def test_crossing_identity_does_not_inflate_primary_diversity(self):
        counts = np.zeros((2, len(STARTS)*8, 5), dtype=int)
        counts[:, ::2, 3] = 30
        counts[:, 1::2, 4] = 30
        scores = r.successful(counts, np.ones(counts.shape[1], bool), 8)
        self.assertEqual(scores["diversity"], 0.)
        self.assertGreater(scores["route_variety"], .5)

    def test_saved_coverage_and_intervals(self):
        for prefix, names in (("", r.ARMS), ("restricted_", r.FOLLOW)):
            with (r.FOLDER/(prefix+"scores.csv")).open(encoding="utf8") as f:
                data = list(csv.DictReader(f))
            keys = [(int(v["seed"]), v["world"], v["arm"]) for v in data]
            self.assertEqual(keys, [(s, w, a) for s in r.SEEDS for w in r.MODES for a in names])
            for row in data:
                self.assertAlmostEqual(sum(float(row[k]) for k in ("survival", "starvation", "injury")), 1.)
            with (r.FOLDER/(prefix+"contrasts.csv")).open(encoding="utf8") as f:
                records = list(csv.DictReader(f))
            for v in records:
                self.assertLessEqual(float(v["low"]), float(v["high"]))

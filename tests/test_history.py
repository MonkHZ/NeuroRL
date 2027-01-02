"""Validate route-history training provenance, observations and paired replay."""

import csv
import hashlib
from importlib.util import find_spec
import json
import unittest
from xml.etree import ElementTree

from tools.build_history_notebook import NOTEBOOK, build, training_source


NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np
    from neurorl.forage import history as h, history_train as train
    from neurorl.forage.threshold_train import TEST_THRESHOLD, VALIDATION_SEEDS


class HistoryFiles(unittest.TestCase):
    def test_source_and_receipt(self):
        self.assertEqual(json.loads(NOTEBOOK.read_text(encoding="utf8")), build())
        path = NOTEBOOK.parents[1]/"results/history/runtime.json"
        receipt = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(receipt["runtime"], "Google Colab")
        self.assertEqual((receipt["validation_seeds"], receipt["test_seeds"],
                          receipt["training_paths_per_seed"]), (32, 128, 8192))
        self.assertEqual(hashlib.sha256(training_source().encode()).hexdigest(), receipt["source_sha256"])

    def test_svg(self):
        from tools.plot_history import FOLDER, render
        svg = (FOLDER/"comparison.svg").read_text(encoding="utf8")
        ElementTree.fromstring(svg)
        self.assertEqual(svg, render())


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for route-history tests")
class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.valid, cls.test_fits = h.load(h.FOLDER, True), h.load(h.FOLDER, False)
        cls.row = cls.valid[0]

    @staticmethod
    def read(name):
        with (h.FOLDER/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    def test_disjoint_seeds_and_features(self):
        self.assertEqual([int(r["seed"]) for r in self.valid], list(range(20100, 20132)))
        self.assertEqual([int(r["seed"]) for r in self.test_fits], list(range(20200, 20328)))
        self.assertFalse(set(h.HISTORY_TEST) & set(h.HISTORY_VALID))
        self.assertFalse((set(h.HISTORY_TEST) | set(h.HISTORY_VALID)) &
                         (set(VALIDATION_SEEDS) | set(TEST_THRESHOLD)))
        for r in self.valid+self.test_fits:
            h.weights(r, None)

    def test_hidden_parameters_and_streams(self):
        for mode in h.SETTINGS:
            good, favored, draws, boundary = train.environment(20200, 1024, mode)
            self.assertTrue(np.all(favored[0].reshape(8, -1).sum(axis=1) == 64))
            self.assertTrue(np.all(good[0] == (.94 if "clear" in mode else .70)))
            if mode.startswith("change"):
                self.assertTrue(np.all((20 <= boundary) & (boundary < 40)))
                self.assertTrue(np.all(good[-1] != good[0]))
            else:
                self.assertTrue(np.all(boundary == 60))
                self.assertTrue(np.all(good[-1] == good[0]))
            self.assertFalse(np.array_equal(draws, train.environment(20200, 1024, mode, True)[2]))
            rate = np.mean(favored[1:20] != favored[:19])
            self.assertAlmostEqual(rate, .005 if "slow" in mode else .14, delta=.012)

    def test_signal_history_uses_observed_crossings_only(self):
        s = h.Evidence((3,))
        s.observe(np.array([True, True, False]), np.array([3, 4, 4]), np.array([True, True, True]))
        np.testing.assert_array_equal(s.last, [1, -1, 0])
        s.observe(np.array([True, False, False]), np.array([4, 3, 3]), np.array([False, False, True]))
        np.testing.assert_array_equal(s.match, [2, 0, 0])
        np.testing.assert_array_equal(s.age, [1, 2, 0])
        np.testing.assert_array_equal(s.count, [2, 1, 0])

    def test_paired_continuations_by_brute_force(self):
        # Copy entire trajectories from turn one. Row j+1 changes only turn j.
        n = 32
        world = train.environment(20100, n)
        good, favored, draws, _ = world
        idx, gain, start, _, action = train.training_pairs(self.row, world)
        table = h.decode(self.row)
        state = np.tile(np.repeat(h.STARTS, n//8), (61, 1)).astype(np.int16)
        z = np.zeros_like(state)
        memory = h.Belief(h.Model.read(self.row), state.shape)
        signals = h.Evidence(state.shape)
        events, moves = [], []
        for t in range(60):
            p = np.where(state < h.N, state, 0)
            kept, base, alt = h.advice(table, p, z, memory.forecast(), signals.count)
            self.assertFalse(((base < h.RIDGE) & (alt >= h.RIDGE)).any())
            if t == 0:
                np.testing.assert_array_equal(base, alt)
            events.append(base[0] != alt[0])
            moves.append(alt[0])
            act = base.copy()
            act[t+1] = alt[t+1]
            state, z, cleared = h.transition(state, p, kept, act, memory, favored[t], good[t], draws[t])
            signals.observe((p % 2 == 1) & (act >= 3) & (state < h.N), act, cleared)
        mask = np.array(events)
        self.assertGreater(mask.sum(), 0)
        np.testing.assert_array_equal(np.where(mask)[0], start)
        np.testing.assert_array_equal(np.array(moves)[mask], action)
        expected = (state[1:] < h.N).astype(int)-(state[0] < h.N)
        np.testing.assert_array_equal(expected[mask], gain)
        self.assertTrue((np.diff(idx, axis=1) > 0).all())

    def test_regression_from_saved_base_policy(self):
        idx, gain, *_ = train.training_pairs(self.row, train.environment(20100, 8192))
        fit = train.fit_models(idx, gain)
        self.assertEqual(len(gain), int(self.row["disputes"]))
        np.testing.assert_allclose(fit.reshape(9, -1), h.weights(self.row, None), atol=1e-10)

    def test_choice_and_evaluation_consistency(self):
        v = self.read("validation_scores")
        means = {a: np.mean([float(r["survival"]) for r in v if r["arm"] == a]) for a in h.VALID_ARMS}
        chosen = h.read_choice(h.FOLDER)
        self.assertEqual(h.select(means), chosen)
        self.assertEqual(set(h.select(dict.fromkeys(h.VALID_ARMS, 1.)).values()), {512})
        a = h.evaluate(self.row, h.SETTINGS[6], chosen, 64)
        b = h.evaluate(self.row, h.SETTINGS[6], None, 64)
        for m in h.MODELS:
            self.assertEqual(a[m], b[f"{m}_{chosen[m]}"])

    def test_refusals_and_accepted_outcomes(self):
        scores = self.read("scores")
        self.assertEqual(len(scores), 128*8*8)
        for r in scores:
            self.assertAlmostEqual(sum(float(r[k]) for k in ("survival", "starvation", "injury")), 1)
            if r["arm"] == "ignore":
                self.assertEqual(float(r["accepted"]), 0)
            if r["arm"] == "always":
                self.assertEqual(float(r["accepted"]), float(r["disputes"]))
            if r["arm"] in h.MODELS:
                self.assertLessEqual(float(r["accepted"]), float(r["disputes"]))
        for r in self.read("probes"):
            self.assertLessEqual(int(r["saved"])+int(r["lost"]), int(r["offers"]))
            self.assertGreaterEqual((2*int(r["followed"])-1)*float(r["predicted_sum"]), 0)

    def test_planned_comparisons(self):
        intervals = self.read("contrasts")
        decisions = self.read("decisions")
        self.assertEqual({r["other"] for r in decisions}, set(h.PLAN))
        for r in decisions:
            checks = {k: float(next(x["low"] for x in intervals if x["metric"] == k and
                                    x["first"] == "history" and x["other"] == r["other"] and
                                    x["world"] == "primary")) > v for k, v in h.MARGINS.items()}
            self.assertEqual(r["passed"], str(all(checks.values())))

    def test_descriptive_probes_reconcile(self):
        rows = self.read("probes")
        phase = self.read("phases")
        self.assertEqual(sum(int(r["offers"]) for r in rows), sum(int(r["offers"]) for r in phase))
        for r in self.read("calibration"):
            seen = [v for v in rows if r["followed"] == v["followed"] and
                    r["proposal"] in ("all", v["proposal"])]
            for key in ("offers", "saved", "lost"):
                self.assertEqual(sum(int(v[key]) for v in seen), int(r[key]))
        rates = {(r["world"], r["phase"]): r for r in phase}
        for r in self.read("adaptation"):
            def change(arm, world):
                return float(rates[world, r["phase"]][arm])-float(rates[world, "before"][arm])

            def response(arm):
                return change(arm, r["start_a"])-change(arm, r["start_b"])

            expected = (response("history")-response("context") if r["arm"] == "history_minus_context"
                        else response(r["arm"]))
            self.assertAlmostEqual(float(r["difference"]), expected, places=8)

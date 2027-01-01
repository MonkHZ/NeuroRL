"""Tests for the Colab export, matched counterfactuals and replay."""

import csv
import hashlib
from importlib.util import find_spec
import json
import unittest
from xml.etree import ElementTree

from tools.build_meals_notebook import NOTEBOOK, build, training_source


NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np
    from neurorl.forage import meal_cost as m, meals_train as train, trust, trust_train as old


class MealFiles(unittest.TestCase):
    def test_colab_receipt(self):
        self.assertEqual(json.loads(NOTEBOOK.read_text(encoding="utf8")), build())
        path = NOTEBOOK.parents[1]/"results/meals/runtime.json"
        receipt = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(receipt["source_sha256"], hashlib.sha256(training_source().encode()).hexdigest())
        self.assertEqual(receipt["runtime"], "Google Colab")
        self.assertEqual((receipt["seeds"], receipt["training_paths_per_seed"]), (128, 8192))

    def test_plot(self):
        from tools.plot_meals import FOLDER, render
        svg = (FOLDER/"comparison.svg").read_text(encoding="utf8")
        ElementTree.fromstring(svg)
        self.assertEqual(svg, render())


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for meal tests")
class MealTests(unittest.TestCase):
    @staticmethod
    def read(name):
        with (m.FOLDER/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    @classmethod
    def setUpClass(cls):
        cls.rows = cls.read("policies")
        cls.row = cls.rows[0]

    def test_training_counts_and_seed_provenance(self):
        self.assertEqual([int(r["seed"]) for r in self.rows], list(range(18200, 18328)))
        self.assertFalse(set(old.TRUST_SEEDS).intersection(m.MEAL_SEEDS))
        for r in self.rows:
            cost, _, seen, full, confidence = m.frozen(r)
            freq = np.array(r["meal_counts"].split(), dtype=int).reshape(18, 2, 4)
            paired = np.array(r["paired"].split(), dtype=int).reshape(2, old.CONTEXTS, 4)
            self.assertEqual(freq.sum(), paired.sum())
            np.testing.assert_array_equal(seen, paired.sum(axis=(1, 2)) > 0)
            np.testing.assert_array_equal(full, old.gate_scores(paired, (0, 1, 2, 3)).ravel() > 0)
            np.testing.assert_array_equal(confidence, old.gate_scores(paired, (0,)).ravel() > 0)
            n = freq.sum(axis=2)
            gain = freq[:, :, 2]-freq[:, :, 1]
            parent = gain.sum(axis=1)/(n.sum(axis=1)+128)
            np.testing.assert_allclose(cost, ((gain+128*parent[:, None])/(n+128)).ravel())
            self.assertFalse(freq[2::3, :, 1:3].any())

    def test_replay_labels_and_no_food_intervention(self):
        n = 256
        seed = int(self.row["seed"])
        world = old.training_world(seed, n)
        saved = world[-1].copy()
        data = train.paired_meals(self.row, world)
        np.testing.assert_array_equal(saved, world[-1])
        cancel = data["cancel"]
        normal, cross, blocked = (data[k] for k in ("normal", "crossed", "blocked"))
        key = data["code"]+cancel*old.CONTEXTS
        label = 2*np.where(cancel, cross, normal)+np.where(cancel, normal, cross)
        counts = np.bincount(4*key+label, minlength=8*old.CONTEXTS)
        np.testing.assert_array_equal(counts, old.paired_outcomes(self.row, n).ravel())
        np.testing.assert_array_equal((cross-blocked)-(normal-blocked), cross-normal)
        self.assertFalse(((normal != blocked) & (data["stay"] == 2)).any())
        self.assertTrue((normal != blocked).any())
        idx = train.indicators(data["code"], data["physical"], data["stay"], data["move"])
        self.assertTrue(np.all(np.diff(idx, axis=1) > 0))
        self.assertTrue(np.all((idx > 0) & (idx < train.COLUMNS)))

    def test_matches_previous_veto_and_split(self):
        params = m.frozen(self.row)
        cancel = np.arange(2*old.CONTEXTS) >= old.CONTEXTS
        gates = dict(simple_veto=cancel, learned_veto=params[3] & cancel,
                     confidence_veto=params[4] & cancel, full=params[3])
        expected, _ = trust.evaluate(self.row, "noisy", 64, gate_map=gates)
        records = []
        actual, _ = m.evaluate(self.row, "noisy", 64, records)
        for arm, scores in expected.items():
            for k, v in scores.items():
                if k != "accepts":
                    self.assertEqual(actual[arm][k], v, (arm, k))
        total = 64*len(m.STARTS)
        self.assertEqual(sum(r["episodes"] for r in records), total)
        self.assertEqual(sum(r["meal_only"]-r["direct_only"] for r in records),
                         total*(actual["meal"]["survival"]-actual["direct"]["survival"]))

    def test_sign_ties_and_unsupported_directions(self):
        cost, coeff, seen, full, conf = m.frozen(self.row)
        args = (np.zeros(2, int), np.array([1, 1]), np.array([0, 3]), np.array([3, 0]))
        coeff.fill(0)
        cost.fill(0)
        seen[:] = True

        def agents():
            raw = m.choices((cost, coeff, seen, full, conf), *args)
            return dict(zip(m.GATES, raw.tolist(), strict=True))

        self.assertEqual(agents()["meal"], [False, False])
        coeff[:, 0, :] = .2
        cost.fill(.3)
        self.assertEqual(agents()["direct"], [True, False])
        self.assertEqual(agents()["direct_veto"], [False, False])
        self.assertEqual(agents()["meal"], [False, True])
        self.assertEqual(agents()["zero_cost"], [True, False])
        seen[:] = False
        for key in ("direct", "meal", "zero_cost", "meal_veto", "direct_veto"):
            self.assertEqual(agents()[key], [False, False])

    def test_skip_windows_and_deaths(self):
        skipped, fed = np.zeros((2, 9, 1, 4), dtype=bool)
        skipped[0, 0] = True
        skipped[4, 0] = True  # too close to the horizon
        fed[1, 0, 0] = fed[3, 0, 0] = fed[5, 0, 1] = fed[6, 0, 2] = True
        np.testing.assert_array_equal(m.delay_counts(skipped, fed), [[2, 1, 0, 0, 0, 1]])

    def test_decision_thresholds_and_data(self):
        scores = self.read("scores")
        self.assertEqual(len(scores), 128*4*14)
        for r in scores:
            self.assertAlmostEqual(sum(float(r[k]) for k in ("starvation", "injury", "survival")), 1)
            if r["arm"].endswith("_veto"):
                self.assertEqual(float(r["starts"]), 0)
                self.assertEqual(float(r["skipped"]), 0)
        out = self.read("decisions")
        self.assertEqual([(r["first"], r["other"]) for r in out], list(m.PLANNED))
        self.assertEqual(len(m.PLANNED), 10)
        tests = [dict(world="primary", first=a, other=b, metric=k, low=cutoff)
                 for a, b in m.PLANNED for k, cutoff in m.MARGINS.items()]
        self.assertFalse(any(r["passed"] for r in m.decisions(tests)))
        for r in tests:
            r["low"] += 1e-5
        self.assertTrue(all(r["passed"] for r in m.decisions(tests)))

    def test_rebuild_first_fit_from_exported_base_policy(self):
        row = self.row
        data = train.paired_meals(row, old.training_world(int(row["seed"]), 8192))
        idx = train.indicators(data["code"], data["physical"], data["stay"], data["move"])
        y = np.column_stack([data["crossed"]-data[k] for k in ("normal", "blocked")])
        coeff = train.fit_regressions(idx, data["cancel"], y)
        cell = train.meal_cell(data["physical"], data["stay"])
        cost = train.meal_table(cell, data["normal"]-data["blocked"])
        expected, fit = m.frozen(row)[:2]
        np.testing.assert_allclose(cost, expected, atol=1e-12)
        np.testing.assert_allclose(coeff, fit, atol=1e-12)

    def test_disjoint_probe_accounting_and_first_difference_totals(self):
        offers = self.read("offers")
        probes = self.read("probes")
        self.assertEqual(sum(int(r["offers"]) for r in offers),
                         sum(int(r[k]) for r in probes for k in ("better", "equal", "worse")))
        self.assertEqual(sum(int(r["food_gain"]) for r in offers),
                         sum(int(r["better"])-int(r["worse"]) for r in probes))
        self.assertTrue(all(r["better"] == r["worse"] == "0" for r in probes if r["action"] == "shelter"))
        pairs = self.read("first")
        scores = self.read("scores")
        for w, trials in m.TRIALS.items():
            paths = trials*len(m.STARTS)
            group = [r for r in pairs if r["world"] == w]
            self.assertEqual(sum(int(r["episodes"]) for r in group), paths*len(m.MEAL_SEEDS))
            net = sum(int(r["meal_only"])-int(r["direct_only"]) for r in group)
            lives = {a: sum(round(paths*float(r["survival"])) for r in scores
                            if r["world"] == w and r["arm"] == a) for a in ("meal", "direct")}
            self.assertEqual(net, lives["meal"]-lives["direct"])

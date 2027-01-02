"""Regression tests for the stronger-evidence study."""

import csv
import hashlib
from importlib.util import find_spec
import json
import unittest
from xml.etree import ElementTree

from tools.build_threshold_notebook import NOTEBOOK, build, training_source


NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np
    from neurorl.forage import threshold as t
    from neurorl.forage.world import STARTS


class ThresholdFiles(unittest.TestCase):
    def test_training_receipt(self):
        self.assertEqual(json.loads(NOTEBOOK.read_text(encoding="utf8")), build())
        path = NOTEBOOK.parents[1]/"results/threshold/runtime.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(meta["source_sha256"], hashlib.sha256(training_source().encode()).hexdigest())
        self.assertEqual(meta["runtime"], "Google Colab")
        self.assertEqual((meta["validation_seeds"], meta["test_seeds"],
                          meta["training_paths_per_seed"], meta["penalty"]), (32, 128, 8192, 128))

    def test_plot(self):
        from tools.plot_threshold import FOLDER, render
        svg = (FOLDER/"comparison.svg").read_text(encoding="utf8")
        ElementTree.fromstring(svg)
        self.assertEqual(svg, render())


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for threshold tests")
class ThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validation = t.load(t.FOLDER, True)
        cls.rows = t.load(t.FOLDER, False)
        cls.row = cls.validation[0]

    @staticmethod
    def read(name):
        with (t.FOLDER/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    def test_fresh_seeds(self):
        self.assertEqual([int(r["seed"]) for r in self.validation], list(range(19100, 19132)))
        self.assertEqual([int(r["seed"]) for r in self.rows], list(range(19200, 19328)))
        self.assertFalse(set(t.VALIDATION_SEEDS) & set(t.TEST_THRESHOLD))
        self.assertFalse(set(t.prior.MEAL_SEEDS) & (set(t.VALIDATION_SEEDS) | set(t.TEST_THRESHOLD)))
        for r in self.validation+self.rows:
            t.prior.frozen(r)

    def test_strict_cutoffs_support_and_cancellation(self):
        params = t.prior.frozen(self.row)
        cost, coeff, support, _, _ = params
        args = (np.zeros(2, int), np.ones(2, int), np.array([0, 3]), np.array([3, 0]))
        support[:] = True
        cost.fill(1000)  # Direct must ignore the separate meal estimate.
        for gain in (-.001, *t.CUTS, .08):
            coeff.fill(0)
            coeff[:, 0, 0] = gain
            take = t.choices(params, *args)
            np.testing.assert_array_equal(take[:-2, 0], gain > t.CUTS)
            self.assertTrue(take[:-1, 1].all())
            self.assertFalse(take[-2, 0])
        support.fill(False)
        self.assertFalse(t.choices(params, *args)[:, 0].any())
        self.assertTrue(t.choices(params, *args)[:-1, 1].all())

    def test_select_checks_both_controls_floor_and_ties(self):
        v = {a: dict(survival=.90, diversity=.35, stable=.04, starts=.01)
             for a in (*t.GRID, "simple_veto")}
        self.assertEqual(t.select(v)[0], "bp400")
        v["bp400"]["starts"] = .0099
        v["bp200"]["stable"] = .034
        v["bp100"]["diversity"] = .33
        v["bp25"]["survival"] = .93
        self.assertEqual(t.select(v), ("bp25", ["bp25", "bp50"]))
        for ref in t.REFERENCES[:2]:
            v[ref]["stable"] = .05
            self.assertEqual(t.select(v), ("bp25", []))
            v[ref]["stable"] = .04

    def test_controls_agree_with_previous_evaluator(self):
        a, _ = t.evaluate(self.row, "noisy", 128)
        b, _ = t.prior.evaluate(self.row, "noisy", 128)
        for k in ("simple_veto", "direct", "split", "joint", "neither", "fixed", "survival"):
            self.assertEqual(a[k], b[k])

    def test_fixed_start_sets_and_consistent_bins(self):
        data = t.prior.probe_data(self.row, "switch")
        a, b = data["stay"], data["move"]
        cancel = data["cancel"]
        take = t.choices(t.prior.frozen(self.row), data["code"], data["physical"],
                         np.where(cancel, b, a), np.where(cancel, a, b))
        self.assertFalse((take[1:-1] & ~take[:-2]).any())
        self.assertTrue(take[:-1, cancel].all())
        probes = list(t.probe(self.row, "switch"))
        self.assertEqual(sum(r["offers"] for r in probes), int((~cancel).sum()))
        for j, label in enumerate(t.GRID):
            keep = list(t.GRID)[j:]
            n = sum(r["offers"] for r in probes if r["above"] in keep)
            self.assertEqual(n, int(take[j, ~cancel].sum()), label)

    def test_validation_matches_saved_decision(self):
        scores = self.read("validation_scores")
        self.assertEqual({int(r["seed"]) for r in scores}, set(t.VALIDATION_SEEDS))
        v = {a: {k: np.mean([float(r[k]) for r in scores if r["arm"] == a])
                 for k in ("survival", "diversity", "stable", "starts")}
             for a in (*t.GRID, "simple_veto")}
        self.assertEqual(t.select(v)[0], t.read_choice(t.FOLDER))

    def test_paired_outcomes_cover_all_paths(self):
        chosen = t.read_choice(t.FOLDER)
        scores = self.read("scores")
        self.assertEqual({int(r["seed"]) for r in scores}, set(t.TEST_THRESHOLD))
        self.assertEqual(len(scores), len(t.ARMS)*4*128)
        first = self.read("first")
        for world, trials in t.TRIALS.items():
            n = trials*len(STARTS)
            lives = {a: sum(round(n*float(r["survival"])) for r in scores
                            if r["arm"] == a and r["world"] == world)
                     for a in (*t.REFERENCES[:2], chosen)}
            for a in t.REFERENCES[:2]:
                rows = [r for r in first if r["world"] == world and r["other"] == a]
                self.assertEqual(sum(int(r["episodes"]) for r in rows), n*128)
                self.assertEqual(sum(int(r["first_only"])-int(r["other_only"]) for r in rows),
                                 lives[chosen]-lives[a])

    def test_planned_limits(self):
        chosen = t.read_choice(t.FOLDER)
        intervals = [dict(r, low=float(r["low"])) for r in self.read("contrasts")]
        expected = list(t.prior.decisions(intervals, [(chosen, a) for a in t.REFERENCES]))
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in expected],
                         self.read("decisions"))

    def test_exploratory_rules_partition_the_extra_starts(self):
        from neurorl.forage.threshold_followup import restricted
        data = t.prior.probe_data(self.row, "noisy")
        cancel = data["cancel"]
        stay, move = data["stay"], data["move"]
        take = restricted(t.prior.frozen(self.row), data["code"], data["physical"],
                          np.where(cancel, move, stay), np.where(cancel, stay, move),
                          chosen=t.read_choice(t.FOLDER))
        self.assertTrue(take[:, cancel].all())
        np.testing.assert_array_equal(take[0] | take[1], take[2])
        np.testing.assert_array_equal(take[0] & take[1], cancel)
        self.assertFalse(take[0, ~cancel & (stay == 2)].any())
        self.assertFalse(take[1, ~cancel & (stay < 2)].any())
        for r in self.read("exploratory_scores"):
            if r["arm"] == "protect_shelter":
                self.assertEqual(float(r["leave_shelter"]), 0)
            if r["arm"] == "protect_feeding":
                self.assertEqual(float(r["skipped"]), 0)

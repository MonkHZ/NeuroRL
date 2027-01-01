"""Check the Colab artifact, hidden-state inference, decision permissions and scores."""

import csv
import hashlib
from importlib.util import find_spec
from itertools import product
import json
import unittest
from xml.etree import ElementTree

from tools.build_confidence_notebook import NOTEBOOK, build, training_source

NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np
    from neurorl.forage import confidence as c, confidence_train as train, routes
    from neurorl.forage.world import N, STATES


class ArtifactTests(unittest.TestCase):
    def test_notebook_matches_google_colab_receipt(self):
        self.assertEqual(json.loads(NOTEBOOK.read_text(encoding="utf8")), build())
        path = NOTEBOOK.parents[1]/"results/confidence/runtime.json"
        receipt = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(receipt["runtime"], "Google Colab")
        self.assertEqual(receipt["seeds"], 96)
        self.assertEqual(receipt["source_sha256"], hashlib.sha256(training_source().encode()).hexdigest())

    def test_plot_tracks_tables(self):
        from tools.plot_confidence import FOLDER, render
        svg = (FOLDER/"comparison.svg").read_text(encoding="utf8")
        ElementTree.fromstring(svg)
        self.assertEqual(render(), svg)


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for confidence tests")
class ConfidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (c.FOLDER/"policies.csv").open(encoding="utf8") as f:
            cls.rows = list(csv.DictReader(f))
        cls.row = cls.rows[0]

    def test_learning_step_against_exact_path_enumeration(self):
        obs = np.array([[1], [0], [-1], [-1]])
        h, rates, mix = .06, np.array([.68, .95]), np.array([.4, .6])
        hazard, updated, fraction, logp = train.expectations(obs, h, rates, mix)
        mass = np.zeros(2)
        hits = np.zeros(2)
        switches = 0.
        for k, rate in enumerate(rates):
            for path in product((1, -1), repeat=4):
                changes = np.count_nonzero(np.diff(path))
                matches = np.count_nonzero(obs[:, 0] == path)
                w = mix[k]*.5*h**changes*(1-h)**(3-changes)*rate**matches*(1-rate)**(3-matches)
                mass[k] += w
                hits[k] += matches*w
                switches += changes*w
        np.testing.assert_allclose(fraction, mass/mass.sum())
        np.testing.assert_allclose(updated, np.clip(hits/(3*mass), .501, .999))
        self.assertAlmostEqual(hazard, switches/(3*mass.sum()))
        self.assertAlmostEqual(logp, np.log(mass.sum()))
        with self.assertRaises(ValueError):
            train.fit_filter(np.zeros((5, 1)))

    def test_filter_age_missing_evidence_symmetry_and_failure(self):
        model = c.Model.read(self.row)
        belief = c.Belief(model, (2,))
        seen, signs = np.array([True, True]), np.array([True, False])
        np.testing.assert_allclose(belief.forecast(), .5)
        belief.update(seen, signs)
        for age in range(1, 10):
            np.testing.assert_allclose(sum(belief.mass), 1.)
            np.testing.assert_allclose(belief.forecast(),
                                       .5+np.array([1, -1])*model.strength*model.decay**age)
            belief.update(~seen, signs)
        prob = belief.update(seen, ~signs)
        self.assertAlmostEqual(prob[0], model.pair_failure(10))
        self.assertAlmostEqual(prob.sum(), 1.)

    def test_split_preserves_flight_and_reset_at_every_state(self):
        self.assertEqual([s.near for s in STATES], [i % 2 for i in range(N)])
        self.assertEqual([int(r["seed"]) for r in self.rows], list(c.TEST_SEEDS))
        x = np.tile(np.arange(c.SIZE), (len(c.ARMS), 1))
        near = x % 2 == 1
        cue = np.zeros((2, c.SIZE), dtype=int)
        changes = 0
        for row in self.rows:
            tables = c.decode(row)
            c.Model.read(row)
            for p in (.04, .5, .96):
                acts, resets = c.decide(tables, x % N, x//N, near, cue,
                                        np.full((6, c.SIZE), p))
                self.assertTrue((resets[5:] == resets[0]).all())
                self.assertTrue(((acts[6::2] >= 3) == (acts[0] >= 3)).all())
                self.assertTrue((acts[5:, ::2] == acts[0, ::2]).all())
                if p == .5:
                    self.assertTrue((acts[5:] == acts[0]).all())
                changes += np.count_nonzero((acts[5] >= 3) != (acts[0] >= 3))
        self.assertGreater(changes, 0)

    def test_independent_replay_of_prior_policies(self):
        row = self.row
        tiled = lambda name: row[name]*3
        # Adapt compact tables to the previous evaluator and its own action indexing.
        old = dict(neither=tiled("gate"), stress=tiled("gate"), action=tiled("aware_gate"),
                   both=tiled("aware_gate"), pooled=tiled("base"), aware=row["aware"],
                   fixed=row["fixed"]*12, survival=row["survival"]*12,
                   fixed_route=row["aware"], survival_route=row["aware"])
        prior, _ = routes.evaluate(old, int(row["seed"]), "switch", 128, follow=True)
        new = c.evaluate(row, "switch", 128)
        for key, name in (("neither", "neither"), ("legacy_joint", "action"),
                          ("legacy_split", "substitute")):
            for field in new[key]:
                self.assertEqual(new[key][field], prior[name][field])

    def test_switch_counts_and_failure_ranking(self):
        for mode, count in zip(c.TRIALS, (2, 2, 0, 4), strict=True):
            flips, _ = c.schedule(123, mode, 32)
            self.assertTrue((flips.sum(axis=0) == count).all())
            self.assertFalse(flips[:9].any())
        y = np.array([True, False, True, False])
        result = c.classification(y, np.array([.9, .5, .5, .1]))
        self.assertEqual(result["auc"], .875)
        self.assertEqual(result["false_alarm"], 0)
        self.assertEqual(result["missed"], .5)
        gaps = []
        diagnostic = c.diagnose(self.row, "noisy", gap_rows=gaps)
        self.assertEqual(diagnostic["last"]["auc"], .5)
        self.assertEqual(sum(r["changed"] for r in gaps), diagnostic["long"]["changed"])
        self.assertEqual(sum(r["failures"]-r["changed"] for r in gaps), diagnostic["last"]["unlucky"])

    def test_complete_ablation_and_prespecified_rules(self):
        with (c.FOLDER/"scores.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        keys = [(int(r["seed"]), r["world"], r["arm"]) for r in rows]
        self.assertEqual(keys, list(product(c.TEST_SEEDS, c.TRIALS, c.ARMS)))
        for r in rows:
            self.assertAlmostEqual(sum(float(r[k]) for k in ("survival", "starvation", "injury")), 1.)
            self.assertLessEqual(float(r["stable"]), float(r["retained"]))
            self.assertEqual(bool(r["brier"]), r["arm"] in c.ARMS[c.FORECAST])
        with (c.FOLDER/"contrasts.csv").open(encoding="utf8") as f:
            tests = list(c.decisions([dict(r, low=float(r["low"])) for r in csv.DictReader(f)]))
        self.assertEqual([r["passed"] for r in tests], [False, True, False])
        self.assertFalse(tests[0]["diversity"])
        self.assertFalse(tests[0]["stable"])
        self.assertFalse(tests[2]["survival"])

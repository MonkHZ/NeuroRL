"""Check survival matching, the Colab receipt and the paired strategy measures."""

import csv
import hashlib
from importlib.util import find_spec
import json
import unittest
from xml.etree import ElementTree

from tools import build_repeat_notebook as repeat
from tools.build_match_notebook import NOTEBOOK, build, training_source

NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np
    from neurorl.forage import history as h, history_match as m


class MatchFiles(unittest.TestCase):
    folder = NOTEBOOK.parents[1]/"results/history-match"

    def test_colab_source(self):
        self.assertEqual(json.loads(NOTEBOOK.read_text(encoding="utf8")), build())
        receipt = json.loads((self.folder/"runtime.json").read_text(encoding="utf8"))
        self.assertEqual(receipt["runtime"], "Google Colab")
        self.assertEqual((receipt["validation_seeds"], receipt["test_seeds"],
                          receipt["training_paths_per_seed"]), (96, 192, 8192))
        self.assertEqual(hashlib.sha256(training_source().encode()).hexdigest(),
                         receipt["source_sha256"])

    def test_replication_source(self):
        self.assertEqual(json.loads(repeat.NOTEBOOK.read_text(encoding="utf8")), repeat.build())
        receipt = json.loads((self.folder/"repeat/runtime.json").read_text(encoding="utf8"))
        self.assertEqual(receipt["runtime"], "Google Colab")
        self.assertEqual((receipt["validation_seeds"], receipt["test_seeds"],
                          receipt["training_paths_per_seed"]), (0, 512, 8192))
        digest = hashlib.sha256(repeat.training_source().encode()).hexdigest()
        self.assertEqual(digest, receipt["source_sha256"])

    def test_pair_accounting(self):
        self.check_pairs(self.folder, 192, 9)
        self.check_pairs(self.folder/"repeat", 512, 4)

    def check_pairs(self, folder, seeds, arms):
        def rows(name):
            with (folder/(name+".csv")).open(encoding="utf8") as f:
                return list(csv.DictReader(f))

        scores = rows("scores")
        self.assertEqual(len(scores), seeds*8*arms)
        survivors = {(r["seed"], r["world"], r["arm"]): int(r["survivors"]) for r in scores}
        self.assertEqual(len(survivors), len(scores))
        common = rows("common")
        self.assertEqual(len(common), seeds*8*2)
        for a, b in zip(common[::2], common[1::2]):
            self.assertEqual((a["arm"], b["arm"]), ("history", "context"))
            self.assertEqual((a["seed"], a["world"], a["shared"]),
                             (b["seed"], b["world"], b["shared"]))
            total = int(a["shared"])
            for r in (a, b):
                total += int(r["exclusive"])
                self.assertEqual(survivors[r["seed"], r["world"], r["arm"]],
                                 int(r["shared"])+int(r["exclusive"]))
            self.assertLessEqual(total, 2048)

    def test_plot(self):
        from tools.plot_history_match import render
        svg = (self.folder/"comparison.svg").read_text(encoding="utf8")
        ElementTree.fromstring(svg)
        self.assertEqual(svg, render())
        svg = (self.folder/"repeat/comparison.svg").read_text(encoding="utf8")
        ElementTree.fromstring(svg)
        self.assertEqual(svg, render(True))


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for matching tests")
class MatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = m.load(m.FOLDER, True)[0]
        cls.choice = m.locked(m.FOLDER)

    def test_locked_selection(self):
        self.assertEqual(list(m.MATCH_VALID), list(range(21100, 21196)))
        self.assertEqual(list(m.MATCH_TEST), list(range(21200, 21392)))
        self.assertEqual(len(m.load(m.FOLDER, False)), 192)
        self.assertFalse((set(m.MATCH_VALID) | set(m.MATCH_TEST)) &
                         (set(h.HISTORY_VALID) | set(h.HISTORY_TEST)))
        self.assertEqual(self.choice["history"], 0)
        rows = m.read(m.FOLDER, "validation_scores")
        self.assertNotIn("diversity", rows[0])
        with self.assertRaises(ValueError):
            m.select(rows[:-1])
        with self.assertRaises(ValueError):
            m.select(rows+[rows[0]])
        for name in ("context", "confidence"):
            table = [r for r in m.read(m.FOLDER, "selection") if r["model"] == name]
            best = min(table, key=lambda r: (abs(float(r["gap"])), abs(int(r["threshold_bp"])),
                                              -int(r["threshold_bp"])))
            self.assertEqual(int(best["threshold_bp"]), self.choice[name])

    def test_ties_and_equivalence_boundaries(self):
        table = {20: 8, -20: 8, 10: 8, -10: 12, 0: 14}
        self.assertEqual(m.nearest(table, 10), 10)
        self.assertEqual(m.nearest(table, 10, 10), -10)
        self.assertEqual(m.nearest(table, 14, 0), -10)
        for lo, hi in ((-m.MARGIN, 0), (0, m.MARGIN)):
            self.assertFalse(any(m.decision(lo, hi, 1., 1.).values()))
        self.assertEqual(m.decision(-.0002, .0002, .001, -.001),
                         dict(matched=True, more_variety=True, more_persistent=False))
        self.assertFalse(m.decision(0., 0., 0., 0.)["more_variety"])

    def test_same_environment_and_unadjusted_rules(self):
        mode = m.SETTINGS[-1]
        ref = h.evaluate(self.row, mode, m.PENALTY, 64)
        design = m.arms(self.choice)
        state, counts, events = m.simulate(self.row, mode, 64, design, "test", np.zeros(8))
        for i, name in zip((0, 3, 5, 7, 8), h.ARMS[:5]):
            live = state[i] < m.N
            self.assertEqual(live.mean(), ref[name]["survival"])
            self.assertEqual(events[1, i].sum()/events[0, i].sum(), ref[name]["trust"])
            for k, value in m.successful(counts[:, i], live, 64).items():
                self.assertEqual(value, ref[name][k])
        np.testing.assert_array_equal(counts[0].sum(axis=-1), 30)

    def test_randomized_control_and_unseen_pairs(self):
        a = np.array([[4, 2]+[0]*6, [1, 2]+[0]*6])
        np.testing.assert_array_equal(m.calibrate(a), [.25, 1.]+[.5]*6)
        for chance, index in ((0., 8), (1., 7)):
            state, counts, events = m.simulate(self.row, m.SETTINGS[0], 64, m.arms(self.choice),
                                               "test", np.full(8, chance))
            np.testing.assert_array_equal(state[6], state[index])
            np.testing.assert_array_equal(counts[:, 6], counts[:, index])
            np.testing.assert_array_equal(events[:, 6], events[:, index])

    def test_replication_uses_identical_rules(self):
        a, b, c = m.test_seed(self.row, choice=self.choice, repeat=True, trials=32)
        d, e, _ = m.test_seed(self.row, choice=self.choice, trials=32)
        self.assertEqual(a, [r for r in d if r["arm"] in ("history", "context",
                                                         "opposite", "context_zero")])
        self.assertEqual(b, e)
        self.assertFalse(c)

    def test_paired_bootstrap(self):
        from neurorl.forage.match_repeat_train import REPEAT_TEST
        self.assertEqual(list(REPEAT_TEST), list(range(22000, 22512)))
        self.assertEqual(self.choice, dict(history=0, context=40, opposite=-40, confidence=30))
        self.check_interval(m.FOLDER, m.MATCH_TEST, 21931)
        self.check_interval(m.FOLDER/"repeat", REPEAT_TEST, 22931)

    def check_interval(self, folder, seeds, rng):
        values = np.zeros(len(seeds))
        for r in m.read(folder, "scores"):
            if r["arm"] in ("history", "context"):
                sign = 1 if r["arm"] == "history" else -1
                values[int(r["seed"])-seeds.start] += sign*int(r["survivors"])/(2048*8)
        sample = np.random.default_rng(rng).choice(values, size=(12000, len(values))).mean(axis=1)
        record = next(r for r in m.read(folder, "contrasts") if r["cohort"] == "all"
                      and r["group"] == "primary" and r["comparator"] == "context"
                      and r["metric"] == "survival")
        self.assertAlmostEqual(values.mean(), float(record["difference"]), places=9)
        for p, key in ((.025, "low"), (.975, "high")):
            self.assertAlmostEqual(np.quantile(sample, p), float(record[key]), places=9)


if __name__ == "__main__":
    unittest.main()

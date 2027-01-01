"""Verify policy provenance, fork timing, restricted inputs and held-out scores."""

import csv
import hashlib
from importlib.util import find_spec
from itertools import product
import json
import unittest
from xml.etree import ElementTree

from tools.build_trust_notebook import NOTEBOOK, build, training_source


NUMPY = find_spec("numpy") is not None
if NUMPY:
    import numpy as np
    from neurorl.forage import confidence as old, trust as t, trust_train as train


class TrustFiles(unittest.TestCase):
    def test_colab_receipt(self):
        self.assertEqual(json.loads(NOTEBOOK.read_text(encoding="utf8")), build())
        path = NOTEBOOK.parents[1]/"results/trust/runtime.json"
        receipt = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(receipt["source_sha256"], hashlib.sha256(training_source().encode()).hexdigest())
        self.assertEqual(receipt["runtime"], "Google Colab")
        self.assertEqual((receipt["seeds"], receipt["training_paths_per_seed"]), (96, 8192))

    def test_plot(self):
        from tools.plot_trust import FOLDER, render
        svg = (FOLDER/"comparison.svg").read_text(encoding="utf8")
        ElementTree.fromstring(svg)
        self.assertEqual(svg, render())


@unittest.skipUnless(NUMPY, "install requirements-rl.txt for gate tests")
class TrustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (t.FOLDER/"policies.csv").open(encoding="utf8") as f:
            cls.rows = list(csv.DictReader(f))
        cls.row = cls.rows[0]

    def test_context_and_rolling_history(self):
        recent = elapsed = np.zeros(1, dtype=np.int16)
        for i, danger in enumerate((1, 0, 1, 1, 0, 0, 0, 0)):
            recent, elapsed = train.advance_history(recent, elapsed, danger, i == 2)
            self.assertEqual(elapsed[0], max(0, i-1))
            self.assertEqual(train.DANGER[recent][0], (1, 1, 1, 2, 1, 1, 1, 0)[i])
        for k, (strength, hunger, danger, gap) in enumerate(train.CONTEXT_GRID):
            state = np.flatnonzero(train.ENERGY == hunger+1)[0]
            p = (.51, .65, .85)[strength]
            for q in (p, 1-p):
                self.assertEqual(train.context(state, q, (0, 6, 7)[danger], (0, 3, 9, 10)[gap]), k)

    def test_paired_copies_match_forcing_one_turn_on_whole_paths(self):
        # Each row replays an entire life from turn 1, with one potential override.
        n = 32
        good, favored, draws = train.training_world(int(self.row["seed"]), n)
        table = old.decode(self.row)
        state = np.tile(np.repeat(t.STARTS, n//len(t.STARTS)), (61, 1)).astype(np.int16)
        z = np.zeros_like(state)
        recent, elapsed = np.zeros((2, n), dtype=np.int16)
        memory = old.Belief(old.Model.read(self.row), state.shape)
        keys = np.full((60, n), -1, dtype=int)
        for turn in range(60):
            physical = np.where(state < t.N, state, 0)
            pred = memory.forecast()
            kept, _, split, joint = train.proposals(table, physical, z, pred)
            mask = split[0] != joint[0]
            row = train.context(physical[0], pred[0], recent, elapsed)
            keys[turn, mask] = row[mask]+train.CONTEXTS*(joint[0, mask] < t.RIDGE)
            split[turn+1] = joint[turn+1]
            state, z, cleared = train.transition(state, physical, kept, split, memory,
                                                 favored[turn], good, draws[turn])
            recent, elapsed = train.advance_history(recent, elapsed, physical[0] % 2, cleared[0])
        outcome = (state[0] < t.N)*2+(state[1:] < t.N)
        bins = (keys*4+outcome)[keys >= 0]
        expected = np.bincount(bins, minlength=8*train.CONTEXTS)
        np.testing.assert_array_equal(train.paired_outcomes(self.row, n).ravel(), expected)

    def test_all_exported_decisions_and_excluded_inputs(self):
        self.assertEqual([int(r["seed"]) for r in self.rows], list(train.TRUST_SEEDS))
        for row in self.rows:
            counts = np.array(row["paired"].split(), dtype=int).reshape(2, train.CONTEXTS, 4)
            self.assertTrue((counts >= 0).all())
            for bits, features in zip(t.read_gates(row), train.GATES.values(), strict=True):
                scores = train.gate_scores(counts, features)
                np.testing.assert_array_equal(scores.ravel() > 0, bits)
                for feature in set(range(4))-set(features):
                    grid = bits.reshape(2, *train.LEVELS_TRUST)
                    self.assertFalse(np.diff(grid, axis=feature+1).any())
        empty = train.gate_scores(np.zeros_like(counts), train.GATES["full"])
        self.assertFalse(empty.any())

    def test_previous_policies_and_extreme_gates(self):
        before = old.evaluate(self.row, "noisy", 128)
        row = dict(self.row, full="0"*(2*t.CONTEXTS), confidence="1"*(2*t.CONTEXTS))
        after, exposure = t.evaluate(row, "noisy", 128)
        self.assertEqual(after["full"], after["split"])
        self.assertEqual(after["confidence"], after["joint"])
        self.assertEqual(exposure.sum(), after["split"]["disputes"]*len(t.STARTS)*128)
        for name in ("split", "joint", "neither", "fixed", "survival"):
            prior = before["long_"+name if name in ("split", "joint") else name]
            for k in after[name].keys() & prior.keys():
                self.assertEqual(after[name][k], prior[k])

    def test_complete_outcomes_and_margins(self):
        def read(name):
            with (t.FOLDER/name).open(encoding="utf8") as f:
                return list(csv.DictReader(f))
        scores = read("scores.csv")
        keys = [(int(r["seed"]), r["world"], r["arm"]) for r in scores]
        self.assertEqual(keys, list(product(train.TRUST_SEEDS, t.TRIALS, t.ARMS)))
        paired = {}
        for r in scores:
            self.assertAlmostEqual(sum(float(r[k]) for k in ("survival", "starvation", "injury")), 1.)
            self.assertLessEqual(float(r["stable"]), float(r["retained"]))
            if r["arm"] in ("full", "split"):
                size = t.TRIALS[r["world"]]*len(t.STARTS)
                key = (r["seed"], r["world"])
                sign = 1 if r["arm"] == "full" else -1
                paired[key] = paired.get(key, 0)+sign*round(size*float(r["survival"]))
        for r in read("paired.csv"):
            delta = int(r["saved"])-int(r["cost"])
            if r["first"] == "identical":
                self.assertEqual(delta, 0)
            for name in ("starved", "killed"):
                delta += int(r["full_"+name])-int(r["split_"+name])
            self.assertEqual(delta, 0)
            paired[r["seed"], r["world"]] -= int(r["saved"])-int(r["cost"])
        self.assertFalse(any(paired.values()))
        tests = list(t.decisions([dict(r, low=float(r["low"])) for r in read("contrasts.csv")]))
        self.assertFalse(any(r["passed"] for r in tests))
        self.assertEqual([r["other"] for r in tests if r["survival"]], ["joint"])
        self.assertEqual([r["other"] for r in tests if not r["diversity"]], ["joint"])

    def test_veto_accepts_only_cancellations(self):
        from neurorl.forage import trust_veto as veto
        for row in self.rows:
            maps = veto.restrictions(row)
            for name, gate in maps.items():
                if name.endswith("_veto"):
                    self.assertFalse(gate[:train.CONTEXTS].any())
            self.assertTrue(maps["always_veto"][train.CONTEXTS:].all())
            self.assertTrue(np.array_equal(maps["learned_veto"][train.CONTEXTS:],
                                           maps["full"][train.CONTEXTS:]))
        with (t.FOLDER/"veto_scores.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        keys = [(int(r["seed"]), r["world"], r["arm"]) for r in rows]
        self.assertEqual(keys, list(product(train.TRUST_SEEDS, t.PRIMARY, veto.ARMS)))
        for r in rows:
            if r["arm"].endswith("_veto"):
                self.assertEqual(float(r["starts"]), 0.)
                self.assertEqual(float(r["skipped"]), 0.)

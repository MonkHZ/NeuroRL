import csv
from importlib.util import find_spec
import unittest

from neurorl import RESULTS
from neurorl.comparison import aggregate
from neurorl.features import cached_kernels, gram
from neurorl.lake import (ARMS, GAMMA, SEEDS, STATES, distance, dynamics, evaluate, greedy,
                          paired_delta, reward, train)


class LakeTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(STATES), 11)
        self.assertEqual(greedy([2, 1, 2, 1]), (0, 2))
        self.assertEqual(reward("native", 14, 15), 1.)
        self.assertEqual(reward("native", 14, 13), 0.)
        self.assertEqual(reward("pain", 4, 5), -.2)
        self.assertEqual(reward("pain", 14, 15), 1.)
        self.assertLess(reward("adaptive", 6, 7), reward("fixed", 6, 7))
        self.assertEqual(reward("adaptive", 0, 4), reward("fixed", 0, 4))
        for s in STATES:
            for dest in range(16):
                self.assertAlmostEqual(reward("progress_pain", s, dest) - reward("progress", s, dest),
                                       reward("pain", s, dest) - reward("native", s, dest))

    def test_potential_telescopes_even_on_failure(self):
        for path in ([0,4,5], [0,4,8,9,13,14,15]):
            bonus = sum(GAMMA**i * (reward("progress", s, d) - reward("native", s, d))
                        for i, (s, d) in enumerate(zip(path, path[1:])))
            self.assertAlmostEqual(bonus, .15 * distance(0))

    def test_evaluate_counts_termination_once_and_splits_ties(self):
        table = {0: (((1.,15),), ((1.,5),), ((1.,0),))}
        policy = {0: (0,1,2)}
        score = evaluate(table, policy, 2)
        self.assertAlmostEqual(score["goal"], 4/9)
        self.assertAlmostEqual(score["hole"], 4/9)
        self.assertAlmostEqual(score["timeout"], 1/9)

    def test_intervals_require_pairing(self):
        x = dict.fromkeys(SEEDS, .75)
        y = dict.fromkeys(SEEDS, .5)
        self.assertEqual(paired_delta(x, y), (25,25,25))
        del y[731]
        with self.assertRaises(ValueError):
            paired_delta(x, y)

    def test_kernel_and_linear_head_match(self):
        self.assertEqual(len(cached_kernels()), 3)
        eye = [[float(i == j) for j in STATES] for i in STATES]
        centered = gram(eye)
        self.assertAlmostEqual(centered[0][0], 1)
        self.assertAlmostEqual(centered[0][1], -.1)
        with self.assertRaises(ValueError):
            gram([[1.]] * len(STATES))
        table = {s: tuple(((1., dest), (0.,s), (0.,s)) for dest in (0,4,5,15)) for s in STATES}
        for arm in ARMS:
            for algo in ("q", "sarsa"):
                args = table, algo, arm, 731
                tabular = list(train(*args, checkpoints=(20,100)))
                head = list(train(*args, kernel=dict(zip(STATES, eye)), checkpoints=(20,100)))
                self.assertEqual(tabular, head)

    def test_committed_seed_data(self):
        for followup in (False, True):
            folder = RESULTS / "lake"
            if followup:
                folder /= "followup"
            self.assertEqual(len(aggregate(folder, followup)), 30)

    @unittest.skipUnless(find_spec("gymnasium"), "install requirements-rl.txt for Gymnasium integration")
    def test_training_replays_committed_policies(self):
        table = dynamics(1/3)
        self.assertEqual([dest for _,dest in table[0][0]], [0,0,4])
        kernels = cached_kernels()
        for name, algo in [("tabular", "q"), ("tabular", "sarsa"), ("Qwen", "q")]:
            file = RESULTS / "lake" / f"{name}-{algo}-policies.csv"
            with file.open(encoding="utf8") as f:
                expected = [r for r in csv.DictReader(f) if r["seed"] == "731" and r["arm"] == "adaptive"]
            results = list(train(table, algo, "adaptive", 731, kernels.get(name)))
            self.assertEqual(len(results), 3)
            for row, (step, policy) in zip(expected, results, strict=True):
                self.assertEqual(int(row["steps"]), step)
                for state in STATES:
                    self.assertEqual(row[f"s{state}"], "".join("LDRU"[a] for a in policy[state]))

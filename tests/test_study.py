"""Fictional responses are test fixtures only. Runs live in temporary directories."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from neurorl.analysis import alpha, score_actions, score_labels
from neurorl.cards import FACTORS, main_cards, probe_cards
from neurorl.chemistry import APPRAISALS, CHANNELS
from neurorl.experiments import action_requests, label_requests, prepare, STUDY
from neurorl.runner import ask_local, collect, load_plan, read_run, validate


def fake_answer(req, model):
    if req["task"] == "action":
        options = req["format"]["properties"]["action"]["enum"]
        return {"action": options[0]}
    rows = []
    for cid in req["card_ids"]:
        score = 0 if model.startswith("flat") else int(cid[1:]) % 4
        if req["task"] == "direct":
            scores = dict.fromkeys(CHANNELS, score/3)
        else:
            scores = dict.fromkeys(APPRAISALS, score)
        rows.append(dict(id=cid, why="unit test only", confidence=.5, **scores))
    return {"ratings": rows}


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = load_plan("labels")
        cls.actions = load_plan("actions")

    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_krippendorff_example_with_singleton_and_missing_raters(self):
        # Krippendorff, Computing Alpha-Reliability, example C and section D.
        units = [[1]*3, [2,2,3,2], [3]*4, [3]*4, [2]*4, [1,2,3,4], [4]*4,
                 [1,1,2,1], [2]*4, [5]*3, [1,1], [None,3]]
        self.assertEqual(round(alpha(units), 3), .815)
        self.assertEqual(round(alpha(units, "interval"), 3), .849)
        self.assertEqual(alpha([[1,1],[2,2]]), 1)
        self.assertLess(alpha([[1,2],[2,1]]), 0)
        self.assertIsNone(alpha([[1,1],[1,1]]))
        self.assertIsNone(alpha([[1],[2]]))

    def test_manifest_matches_code(self):
        prepare(self.folder)
        for filename in ("labels.jsonl", "actions.jsonl", "cards.jsonl"):
            self.assertEqual((STUDY / filename).read_bytes(), (self.folder / filename).read_bytes())

    def test_design_and_blinding(self):
        cards = main_cards()
        self.assertEqual(len(cards), 300)
        for factor in FACTORS:
            self.assertEqual(sum(c["factor"] == factor for c in cards), 30)
        self.assertEqual(sum(c["factor"] == "quiet" for c in cards), 60)
        self.assertEqual(len({c["views"]["A"] for c in cards}), 300)
        self.assertTrue(all(c["views"]["A"] != c["views"]["B"] for c in cards))
        features = {"place", "light", "health", "food", "surroundings", "event", "tone"}
        self.assertTrue(all(set(c["features"]) == features for c in cards))
        self.assertTrue(all(set(c) == {"id", "split", "views"} for c in probe_cards()))
        self.assertEqual(len(self.labels), 128)
        self.assertEqual(sum(len(r["card_ids"]) for r in self.labels.values()), 1248)
        group = {c["id"]: c["group"] for c in cards}
        for req in self.labels.values():
            self.assertLessEqual(len(req["card_ids"]), 10)
            if req["split"] == "main":
                self.assertEqual(len({group[k] for k in req["card_ids"]}), 10)
            self.assertNotIn("previous_threat", req["prompt"])
            self.assertNotIn("condition", req["prompt"])

    def test_reject_bad_responses(self):
        req = self.labels["appraisal-A-01"]
        for field, value in (("confidence", True), ("why", "word " * 21), ("warning", 4),
                             ("control", 1.5), ("id", "extra"), ("novelty", -1), ("words", "leak")):
            data = fake_answer(req, "fixture")
            data["ratings"][0][field] = value
            with self.assertRaises(ValueError):
                validate(req, data)
        data = fake_answer(req, "fixture")
        data["ratings"][0] = data["ratings"][1]
        with self.assertRaises(ValueError):
            validate(req, data)
        bad = self.labels["direct-A-01"]
        data = fake_answer(bad, "fixture")
        data["ratings"][0]["stress"] = float("nan")
        with self.assertRaises(ValueError):
            validate(bad, data)
        with self.assertRaises(ValueError):
            validate(next(iter(self.actions.values())), {"action": "reset"})

    def test_ollama_contract_without_network(self):
        req = self.labels["appraisal-A-01"]
        answer = fake_answer(req, "fixture")
        with patch("neurorl.runner.HTTPConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({"done": True, "message": {"content": json.dumps(answer)}})
            self.assertEqual(ask_local(req, "unit"), answer)
            payload = json.loads(http.return_value.request.call_args.kwargs["body"])
            self.assertEqual(payload["format"], req["format"])
            self.assertFalse(payload["stream"])
            self.assertEqual(payload["options"]["temperature"], 0)

    def test_resume_rejects_changed_inputs_and_incomplete_gate(self):
        path = self.folder / "fixture.jsonl"
        collect(self.labels, path, "A", "model-A", 1, ask=fake_answer)
        collect(self.labels, path, "A", "model-A", 1, ask=fake_answer)
        self.assertEqual(len(read_run(path, self.labels)[1]), 2)
        with self.assertRaises(ValueError):
            collect(self.labels, path, "A", "model-B", 1, ask=fake_answer)
        with self.assertRaises(ValueError):
            score_labels([path]*3, self.labels)
        stale = {k: dict(v, sha256="stale") for k, v in self.labels.items()}
        with self.assertRaises(ValueError):
            read_run(path, stale)

    def test_full_pipeline_and_flat_scores(self):
        for tag, passed in (("agree", True), ("flat", False)):
            paths = []
            for family in "ABC":
                path = self.folder / f"{tag}-{family}.jsonl"
                collect(self.labels, path, family, tag+family, ask=fake_answer)
                paths.append(path)
            summary, cards = score_labels(paths, self.labels)
            self.assertEqual(summary["gate"], "pass" if passed else "fail")
            self.assertEqual(summary["qualifying_dimensions"], 9 if passed else 0)
            self.assertEqual(summary["main_events"], 300)
            self.assertEqual(len(cards), 312)
            self.assertEqual(summary["diagnostics"]["light"]["groups"], 10)
            self.assertEqual(cards["C003"]["appraisal"]["approval"]["between_family_sd"], 0)
            with self.assertRaises(ValueError):
                score_labels([paths[0]] * 3, self.labels)

    def test_paired_actions(self):
        path = self.folder / "actions.jsonl"
        self.assertEqual(len(self.actions), 135)
        collect(self.actions, path, "A", "fixture", ask=fake_answer)
        report = score_actions(path, self.actions)
        for w in report["workouts"].values():
            for sweep in w["results"]:
                self.assertEqual(sweep["changed_action"], 0)
                self.assertEqual(sweep["scenes"], 5)

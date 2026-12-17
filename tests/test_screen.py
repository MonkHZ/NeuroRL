import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from neurorl import RESULTS
from neurorl.analysis import summarize
from neurorl.local import ask, collect_local
from neurorl.runner import read_run, validate
from neurorl.screen import screen_cards, screen_plan


class ScreenTests(unittest.TestCase):
    def test_matched_screen_cannot_decide_the_gate(self):
        cards = screen_cards()
        self.assertEqual(len(cards), 30)
        self.assertEqual(sum(c["factor"]=="quiet" for c in cards), 6)
        self.assertEqual(len({c["group"] for c in cards}), 10)
        plan = screen_plan()
        self.assertEqual(len(plan), 120)
        self.assertTrue(all(len(q["card_ids"]) == 1 for q in plan.values()))
        report = json.loads((RESULTS / "screen.json").read_text(encoding="utf8"))
        self.assertEqual(report["included_ids"], [c["id"] for c in cards])
        self.assertEqual(report["gate"], "not evaluated")
        self.assertNotIn("qualifying_dimensions", report)
        with self.assertRaises(ValueError):
            summarize({}, cards)

    def test_validation_checks_discrete_scale(self):
        req = next(r for r in screen_plan().values() if r["task"] == "direct")
        fields = req["format"]["properties"]["ratings"]["items"]["properties"]
        card = {k: 0.5 for k in fields}
        card.update(id=req["card_ids"][0], why="test fixture only")
        answer = {"ratings": [card]}
        validate(req, answer)
        card["liking"] = .51
        with self.assertRaises(ValueError):
            validate(req, answer)

    def test_incomplete_generation_is_rejected(self):
        req = next(iter(screen_plan().values()))
        with patch("neurorl.local.call", return_value={"choices": [{"finish_reason": "length"}]}):
            with self.assertRaises(ValueError):
                ask((1, "unused"), req)

    def test_local_collection_validates_identity_and_resumes(self):
        plan = dict(list(screen_plan().items())[:3])
        def fixture(server, req):
            fields = req["format"]["properties"]["ratings"]["items"]["properties"]
            card = dict.fromkeys(fields, 0)
            card.update(id=req["card_ids"][0], why="test fixture only")
            return {"ratings": [card]}, {}
        with TemporaryDirectory() as folder, patch("neurorl.local.ask", side_effect=fixture) as mocked:
            path = Path(folder) / "run.jsonl"
            collect_local(plan, path, "A", "one", None, 2, 1)
            collect_local(plan, path, "A", "one", None, 2)
            self.assertEqual(mocked.call_count, 3)
            self.assertEqual(set(read_run(path, plan)[1]), set(plan))
            with self.assertRaises(ValueError):
                collect_local(plan, path, "A", "two", None, 2)

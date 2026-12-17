from html.parser import HTMLParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurorl.chemistry import CHANNELS, TAU, Levels
from neurorl.pilot import checks, replay
from neurorl.report import render


class ReportMarkup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.items, self.columns = 0, 0, 0
        self.ids, self.script = set(), ""

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        self.rows += int(tag == "th" and fields.get("scope") == "row")
        self.items += int(tag == "li")
        self.columns += int(tag == "td")
        if "id" in fields:
            self.ids.add(fields["id"])

    def handle_data(self, data):
        if "const data=" in data:
            self.script = data


class ReportTests(unittest.TestCase):
    def test_report_contains_all_controls_and_results(self):
        rows, _ = replay()
        with TemporaryDirectory() as folder:
            page = Path(folder) / "report.html"
            render(rows, checks(rows), page)
            html = page.read_text(encoding="utf-8")
        self.assertNotIn("{{", html)
        self.assertNotIn("https://", html)
        parser = ReportMarkup()
        parser.feed(html)
        parser.close()
        self.assertEqual((parser.rows, parser.items, parser.columns), (12, 13, 120))
        self.assertEqual(parser.ids, {"first", "second", "one", "two", "horizon", "plot", "time", "note"})
        data, _ = json.JSONDecoder().raw_decode(parser.script.split("const data=")[1])
        self.assertEqual(list(data), list(rows))
        for key, row in data.items():
            states = row["profiles"]
            self.assertEqual(set(states), {"target", "0.2", "2", "30", "300"})
            self.assertEqual(row["event"], rows[key]["event"])
            for i, name in enumerate(CHANNELS):
                self.assertAlmostEqual(states["target"][i], rows[key][name], places=5)
                # Independent closed-form check for repeated constant targets.
                if key != "E11":
                    for t in ("0.2", "2", "30", "300"):
                        n = round(float(t)*5)
                        base = getattr(Levels(), name)
                        goal = rows[key][name]
                        expected = goal + (base-goal)*(1-.2/TAU[name])**n
                        self.assertAlmostEqual(states[t][i], expected, places=5)
        self.assertAlmostEqual(data["E11"]["profiles"]["300"][5], .46, places=5)

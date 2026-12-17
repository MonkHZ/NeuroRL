"""Make a self-contained HTML report. The browser displays precomputed states."""

from dataclasses import astuple
from html import escape
import json
from pathlib import Path

from .chemistry import APPRAISALS, CHANNELS, State, Appraisal, settings
from .pilot import source_rows


def profiles(rows):
    result = {}
    snapshots = {1: "0.2", 10: "2", 150: "30", 1500: "300"}
    for source in source_rows():
        key = source["id"]
        e = Appraisal(**{k: int(source.get(k, 0)) for k in APPRAISALS})
        state = State(previous_threat=float(source["previous_threat"]))
        profiles = {"target": [rows[key][k] for k in CHANNELS] + [rows[key]["horizon"]]}
        for step in range(1, max(snapshots)+1):
            state = state.step(e)
            if step in snapshots:
                profiles[snapshots[step]] = [*astuple(state.levels), settings(state.levels)["horizon"]]
        result[key] = {
            "event": source["event"],
            "profiles": {t: [round(v, 6) for v in vs] for t, vs in profiles.items()},
        }
    return result


def render(rows, checks, destination):
    template = Path(__file__).with_name("pilot.html").read_text(encoding="utf-8")
    body = []
    for r in rows.values():
        cells = "".join(f'<td style="--v:{r[k]:.6f}">{r[k]:.3f}</td>' for k in CHANNELS)
        body.append(f'<tr><th scope="row">{escape(r["id"])}</th><td>{escape(r["event"])}</td>{cells}'
                    f'<td>{r["horizon"]:.1f}</td><td>{r["entropy_ratio"]:.2f}×</td>'
                    f'<td>{r["risk_q"]:.2f}</td></tr>')
    items = "".join(f"<li>{escape(name)}</li>" for name in checks)
    payload = json.dumps(profiles(rows), ensure_ascii=True).replace("<", r"\u003c")
    page = template.replace("{{TABLE}}", "".join(body)).replace("{{CHECKS}}", items)
    destination.write_text(page.replace("{{DATA}}", payload), encoding="utf-8", newline="\n")

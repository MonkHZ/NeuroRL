"""Plot differences between history and validation-selected context."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

FOLDER = Path(__file__).resolve().parents[1]/"results/history-match"


def render(repeat=False):
    folder = FOLDER/"repeat" if repeat else FOLDER
    n = 512 if repeat else 192
    with (folder/"contrasts.csv").open(encoding="utf8") as f:
        data = {(r["group"], r["cohort"], r["metric"]): r
                for r in csv.DictReader(f) if r["comparator"] == "context"}
    ink, sub, teal, brown = "#112e3b", "#40586a", "#006c65", "#a54921"
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 780" '
             'role="img" aria-labelledby="title desc">',
             '<title id="title">What changes when the agent uses route history?</title>',
             '<desc id="desc">Differences from context in survival, successful variety '
             f'and persistent differences. Bars show 95% intervals across {n} training seeds. '
             'Shading marks the allowed survival gap.</desc>',
             '<rect width="1060" height="780" fill="#f7fafb"/>',
             '<g font-family="Arial, sans-serif">']

    def label(x, y, value, size=17, color=ink, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    def segment(x0, x1, y, color, width):
        lines.append(f'<line x1="{x0:.2f}" x2="{x1:.2f}" y1="{y}" y2="{y}" '
                     f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    label(34, 41, "What changes when the agent uses route history?", 28, bold=True)
    label(34, 74, "History minus context at the cutoff chosen on validation lives. "
          "Dots show averages and bars show 95% intervals.", 17, sub)
    panels = (("survival", "Survival", "lives per 10,000", 10000, 2, 111),
              ("diversity", "Successful variety", "percentage points", 100, 3, 303),
              ("stable", "Distinct strategies lasting both halves", "percentage points", 100, 3, 526))
    rows = [("primary", "all", "All settings"), ("steady", "all", "Steady conditions"),
            ("changing", "all", "Changing conditions"), ("primary", "shared", "Shared survivors only")]
    center = 472
    for metric, title, unit, scale, digits, top in panels:
        selected = rows[:3] if metric == "survival" else rows
        values = [tuple(scale*float(data[group, cohort, metric][k])
                        for k in ("difference", "low", "high")) for group, cohort, _ in selected]
        extent = max(abs(v) for triple in values for v in triple)
        step = 198/max(extent, 3 if metric == "survival" else .001)
        height = 34*len(values)
        label(34, top+15, title, 21, bold=True)
        label(1026, top+15, f"Difference in {unit}  [95% interval]", 16, sub, anchor="end")
        if metric == "survival":
            lines.append(f'<rect x="{center-3*step:.2f}" y="{top+34}" width="{6*step:.2f}" '
                         f'height="{height}" fill="#d8efe5"/>')
        lines.append(f'<path d="M{center} {top+34}v{height}" stroke="#748b99" stroke-width="1.5"/>')
        for i, ((_, _, group), (d, lo, hi)) in enumerate(zip(selected, values)):
            y = top+51+34*i
            color = teal if d >= 0 else brown
            label(34, y+6, group, 17, ink if i == 0 else sub, i == 0)
            segment(center+lo*step, center+hi*step, y, color, 4)
            lines.append(f'<circle cx="{center+d*step:.2f}" cy="{y}" r="6.5" '
                         f'fill="{color}" stroke="white" stroke-width="1.5"/>')
            effect = f"{d:+.{digits}f}   [{lo:+.{digits}f}, {hi:+.{digits}f}]"
            label(1026, y+6, effect.replace("-", "−"), 18, ink, i == 0, "end")
        for x, val in ((274, "Lower"), (center, "0"), (670, "Higher")):
            label(x, top+height+54, val, 15, sub, anchor="middle")
        if metric == "survival":
            label(1026, top+height+54, "Shading marks the ±3 margin", 15, teal, anchor="end")
        segment(34, 1026, top+height+72, "#cfdae1", 1)
    label(34, 764, f"{n} independent test fits  ·  8 settings  ·  {n*16384:,} paired lives  ·  "
          "Only the pooled comparison was primary.", 16, sub)
    return "\n".join(lines+["</g>", "</svg>", ""])


if __name__ == "__main__":
    for repeat in (False, True):
        path = (FOLDER/"repeat" if repeat else FOLDER)/"comparison.svg"
        path.write_text(render(repeat), encoding="utf8", newline="\n")

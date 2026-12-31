"""Render the three prespecified contrasts as a dependency-free interval plot."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

FOLDER = Path(__file__).resolve().parents[1]/"results/routes"


def render(folder=FOLDER):
    with (folder/"contrasts.csv").open(encoding="utf8") as f:
        data = {(r["arm"], r["metric"]): [100*float(r[k]) for k in ("low", "delta", "high")]
                for r in csv.DictReader(f) if r["world"] == "switch" and r["baseline"] == "neither"}
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 447" role="img">',
           '<title>Effects of using route evidence relative to neither learner using it</title>',
           '<desc>Action selection increased successful variety and reduced survival. '
           'There was no clear increase in persistent diversity.</desc>',
           '<rect width="1140" height="447" fill="#f7f9fa" rx="15"/>',
           '<g font-family="Arial, sans-serif" fill="#183349">']

    def text(x, y, body, size=17, weight=400, align="start", color="#183349"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{align}" fill="{color}">{escape(body)}</text>')

    def line(x, y, end, bottom, color="#d6e2e8", width=1):
        out.append(f'<path d="M{x:.2f} {y} L{end:.2f} {bottom}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-linecap="round"/>')

    text(32, 46, "Using route evidence changed how the agent survived", 28, 700)
    text(32, 78, "Change in percentage points compared with withholding route evidence from both decisions", 19)
    text(32, 135, "Evidence used for", 18, 700)
    line(32, 150, 1100, 150)
    arms = (("stress", "Stress only"), ("action", "Action only"), ("both", "Both"))
    for i, (_, label) in enumerate(arms):
        text(32, 194+62*i, label, 19, 600)
    for j, (metric, title, ticks) in enumerate((
            ("survival", "Survival", (-1.5, -1, -.5, 0, .5)),
            ("diversity", "Successful variety", (-2, 0, 4, 8, 12)),
            ("stable", "Persistent variety", (-.6, -.3, 0, .3, .6)))):
        start = 218 + j*305

        def position(x):
            return start+209*(x-ticks[0])/(ticks[-1]-ticks[0])

        text(start, 135, title, 19, 700)
        for tick in ticks:
            x = position(tick)
            line(x, 160, x, 341, "#748a99" if tick == 0 else "#dce5ea", 2 if tick == 0 else 1)
            text(x, 366, f"{tick:g}".replace("-", "−"), 15, align="middle")
        for i, (arm, _) in enumerate(arms):
            low, estimate, high = data[arm, metric]
            color = "#ae402a" if high < 0 else "#007565" if low > 0 else "#506984"
            y = 188+62*i
            line(position(low), y, position(high), y, color, 4)
            out.append(f'<circle cx="{position(estimate):.2f}" cy="{y}" r="6" fill="{color}" '
                       'stroke="#ffffff" stroke-width="1.5"/>')
            text(start+282, y+6, f"{estimate:+.2f}".replace("-", "−"), 18, 700, "end", color)
    line(32, 386, 1100, 386)
    text(32, 419, "Dots show mean changes. Lines show 98.33% paired bootstrap intervals across 96 seeds. Each panel has its own scale.", 16)
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    (FOLDER/"comparison.svg").write_text(render(), encoding="utf8", newline="\n")

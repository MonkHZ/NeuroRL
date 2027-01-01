"""Show the planned timing intervention and exploratory vetoes on separate scales."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

FOLDER = Path(__file__).resolve().parents[1]/"results/trust"


def render(folder=FOLDER):
    effects = {}
    for file in ("contrasts.csv", "veto_contrasts.csv"):
        with (folder/file).open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                if r["world"] == "primary" and r["other"] == "split":
                    effects[r["first"], r["metric"]] = [
                        100*float(r[k]) for k in ("low", "difference", "high")]
    ink, muted, teal, red = "#142f46", "#475f70", "#00695d", "#a63922"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1150 532" role="img">',
           '<title>Changes relative to always separating escape timing from route choice</title>',
           '<desc>The learned gate slightly reduced survival. In an exploratory replay, '
           'allowing only cancellations improved survival slightly and preserved variety.</desc>',
           '<rect width="1150" height="532" rx="18" fill="#f7fafb"/>',
           '<g font-family="Arial, sans-serif">']

    def text(x, y, body, size=18, color=ink, weight=400, align="start"):
        out.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{align}" fill="{color}">{escape(body)}</text>')

    def line(x, y, end, bottom, color="#d3dfe5", width=1):
        out.append(f'<path d="M{x:.2f} {y} L{end:.2f} {bottom}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-linecap="round"/>')

    text(34, 48, "When should the forecast change the decision to flee?", 29, weight=700)
    text(34, 83, "Difference from always separating timing and route choice, in percentage points", 20, muted)
    text(34, 177, "PLANNED TEST", 15, muted, 700)
    text(34, 266, "EXPLORATORY REPLAY", 15, muted, 700)
    line(34, 236, 1116, 236)
    groups = (("full", "Learn when to start or cancel", 207),
              ("learned_veto", "Learn when to cancel", 299),
              ("confidence_veto", "Use confidence alone to cancel", 353),
              ("always_veto", "Accept all proposed cancellations", 407))
    for _, label, y in groups:
        text(34, y+6, label, 18, weight=600)
    panels = (("survival", "Survival", 365, -.08, .05, (-.08, -.04, 0., .04)),
              ("diversity", "Different successful patterns", 784, -.25, .5, (-.2, 0., .2, .4)))
    for key, name, left, low, high, ticks in panels:
        def pos(value):
            return left+(value-low)*249/(high-low)

        text(left, 134, name, 21, weight=700)
        for tick in ticks:
            x = pos(tick)
            label = f"{tick:+g}".replace("-", "−") if tick else "0"
            text(x, 164, label, 15, muted, 400, "middle")
            line(x, 178, x, 432, muted if not tick else "#d3dfe5", 2 if not tick else 1)
        for arm, _, y in groups:
            lo, mid, hi = effects[arm, key]
            color = teal if lo > 0 else red if hi < 0 else muted
            line(pos(lo), y, pos(hi), y, color, 4)
            out.append(f'<circle cx="{pos(mid):.2f}" cy="{y}" r="7" fill="{color}"/>')
            text(left+330, y+6, f"{mid:+.3f}".replace("-", "−"), 19, color, 700, "end")
    line(34, 453, 1116, 453)
    text(34, 483, "Lines show 98.75% paired intervals across 96 trained policies. The two panels use different scales.", 17, muted)
    text(34, 509, "The replay uses new episodes with the same policies. Each veto still requires a forecast against crossing.", 17, muted)
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (FOLDER/"comparison.svg").write_text(render(), encoding="utf8", newline="\n")

"""Plot the split decision tradeoff and a descriptive check of predicted reversals."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

FOLDER = Path(__file__).resolve().parents[1]/"results/confidence"


def render(folder=FOLDER):
    with (folder/"contrasts.csv").open(encoding="utf8") as f:
        effects = {r["metric"]: [100*float(r[k]) for k in ("low", "difference", "high")]
                   for r in csv.DictReader(f) if r["world"] == "primary" and
                   r["first"] == "long_split" and r["other"] == "long_joint"}
    with (folder/"gaps.csv").open(encoding="utf8") as f:
        gaps = [r for r in csv.DictReader(f) if r["world"] == "noisy"]
    ink, muted, green, red, gray = "#132f45", "#425e71", "#006d60", "#ac3e27", "#d5e0e6"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 660" role="img">',
           '<title>Survival tradeoff and confidence after a failed crossing</title>',
           '<desc>Separating decisions raises survival while reducing variety. '
           'After short gaps the model overestimates how often noisy routes change.</desc>',
           '<rect width="1080" height="660" rx="18" fill="#f6f9fa"/>',
           '<g font-family="Arial, sans-serif">']

    def text(x, y, body, size=18, color=ink, weight=400, anchor="start"):
        out.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{escape(body)}</text>')

    def line(x, y, x2, y2, color=gray, width=1):
        out.append(f'<path d="M{x:.2f} {y} L{x2:.2f} {y2}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-linecap="round"/>')

    def dot(x, y, color, hollow=False):
        fill = "#f6f9fa" if hollow else color
        out.append(f'<circle cx="{x:.2f}" cy="{y}" r="6" stroke="{color}" '
                   f'stroke-width="3" fill="{fill}"/>')

    def signed(x):
        return f"{x:+.2f}".replace("-", "−")

    text(34, 44, "Separating when to flee from where to go", 29, weight=700)
    text(34, 77, "Split minus joint decision, both using full history. Changes in percentage points with 98.33% intervals.", 19, muted)
    for i in range(-8, 3, 2):
        x = 688+55*i
        line(x, 106, x, 268, muted if not i else gray, 2 if not i else 1)
        text(x, 291, str(i).replace("-", "−"), 16, muted, anchor="middle")
    for i, (key, name) in enumerate((("survival", "Survival"), ("diversity", "Successful variety"),
                                    ("stable", "Persistent variety"))):
        y = 133+54*i
        lo, mid, hi = effects[key]
        color = green if mid > 0 else red
        text(34, y+6, name, 20, weight=600)
        line(688+55*lo, y, 688+55*hi, y, color, 5)
        dot(688+55*mid, y, color)
        text(878, y+6, signed(mid), 20, color, 700, "end")
        text(896, y+6, f"[{signed(lo)}, {signed(hi)}]", 17, muted)
    line(34, 316, 1046, 316)
    text(34, 360, "How often did a failure signal a reversal?", 27, weight=700)
    text(34, 392, "Separate diagnostic on noisy routes, after a success on a crossing that was favorable at the time.", 19, muted)
    text(34, 438, "Time since success", 17, muted, 600)
    for i in (0, 25, 50, 75, 100):
        x = 248+5.5*i
        text(x, 438, f"{i}%", 16, muted, anchor="middle")
        line(x, 453, x, 625)
    text(905, 438, "Actual", 17, green, 700, "end")
    text(1038, 438, "Predicted", 17, red, 700, "end")
    for i, (lo, label) in enumerate(((1, "1–2 turns"), (3, "3–5 turns"),
                                     (6, "6–10 turns"), (11, "11+ turns"))):
        y = 472+46*i
        rows = [r for r in gaps if int(r["minimum"]) == lo]
        n = sum(int(r["failures"]) for r in rows)
        actual, pred = [100*sum(float(r[k]) for r in rows)/n for k in ("changed", "long_sum")]
        text(34, y+6, label, 19)
        x1, x2 = 248+5.5*actual, 248+5.5*pred
        line(x1, y, x2, y, "#93a9b8", 4)
        dot(x1, y, green)
        dot(x2, y, red, True)
        text(905, y+6, f"{actual:.1f}%", 19, green, 700, "end")
        text(1038, y+6, f"{pred:.1f}%", 19, red, 700, "end")
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (FOLDER/"comparison.svg").write_text(render(), encoding="utf8", newline="\n")

"""Render the ten predeclared results from the saved paired intervals."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

FOLDER = Path(__file__).resolve().parents[1]/"results/meals"
LABELS = dict(simple_veto="Simple veto", learned_veto="Learned veto",
              confidence_veto="Confidence veto", split="route choice only",
              neither="no route evidence", meal_veto="Meal veto", direct_veto="direct veto",
              meal="Meal", direct="direct", full="earlier timing rule")


def render():
    with (FOLDER/"decisions.csv").open(encoding="utf8") as f:
        tests = list(csv.DictReader(f))
    with (FOLDER/"contrasts.csv").open(encoding="utf8") as f:
        data = {(r["first"], r["other"], r["metric"]): r for r in csv.DictReader(f)
                if r["world"] == "primary"}
    dark, muted, green, red = "#102c42", "#476176", "#006c61", "#b23f24"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 664" role="img" '
           'aria-labelledby="title desc">',
           '<title id="title">Escape cancellation and missed meals</title>',
           '<desc id="desc">Only the three cancellation rules compared with route choice alone '
           'pass all three tests. Meal costs lower survival relative to direct learning.</desc>',
           '<rect width="1210" height="664" fill="#f9fbfc"/>',
           '<g font-family="Arial, sans-serif">']

    def text(x, y, label, size=16, color=dark, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    def x(value):
        return round(360+(value+18)*15, 2)

    def number(v, places):
        return f"{v:+.{places}f}".replace("-", "−")

    text(26, 42, "Cancelling an escape gave a small survival gain", 29, dark, True)
    text(26, 74, "128 fresh training seeds   /   Two surprise route changes   /   Differences from the named reference", 18, muted)
    text(26, 122, "Candidate vs reference", 17, dark, True)
    text(360, 110, "Survivors per 10,000 episodes", 17, dark, True)
    text(758, 110, "Effect [99.5% interval]", 17, dark, True)
    for col, name in ((1015, "Variety"), (1134, "Persistent")):
        text(col, 110, name, 17, dark, True, "middle")
        text(col, 132, "change in pp", 14, muted, False, "middle")
    for i in range(len(tests)):
        fill = "#e2f3ee" if tests[i]["passed"] == "True" else ("#eef3f6" if i % 2 else "#ffffff")
        svg.append(f'<rect x="16" y="{150+43*i}" width="1178" height="42" fill="{fill}"/>')
    for tick in (-18, -12, -6, 0, 6):
        text(x(tick), 137, str(tick).replace("-", "−"), 14, muted, False, "middle")
        tone = dark if not tick else "#cbd7df"
        svg.append(f'<path d="M{x(tick)} 148V579" stroke="{tone}" stroke-width="1.3"/>')
    for i, r in enumerate(tests):
        y = 171+i*43
        a, b = r["first"], r["other"]
        s = data[a, b, "survival"]
        d, low, high = [1e4*float(s[k]) for k in ("difference", "low", "high")]
        color = green if low > 0 else red if high < 0 else muted
        text(26, y+6, f"{LABELS[a]} vs {LABELS[b].lower()}", 16, dark, r["passed"] == "True")
        svg.append(f'<path d="M{x(low)} {y}H{x(high)}" stroke="{color}" stroke-width="3.5" '
                   'stroke-linecap="round"/>')
        svg.append(f'<circle cx="{x(d)}" cy="{y}" r="5.7" fill="{color}"/>')
        text(758, y+6, f"{number(d, 2)} [{number(low, 2)}, {number(high, 2)}]", 16, color, True)
        for col, key in ((1015, "diversity"), (1134, "stable")):
            text(col, y+6, number(100*float(data[a, b, key]["difference"]), 3),
                 17, dark, False, "middle")
    text(26, 613, "Green rows passed all three tests. All ten comparisons stayed within both diversity limits.", 17, dark, True)
    text(26, 641, "Intervals resample paired seeds. The limits allow losses below 1 percentage point (pp) in variety and 0.5 pp in persistent differences.", 16, muted)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (FOLDER/"comparison.svg").write_text(render(), encoding="utf8", newline="\n")

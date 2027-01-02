"""Plot the held-out threshold sweep from the published CSV files."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

FOLDER = Path(__file__).resolve().parents[1]/"results/threshold"


def read(name):
    with (FOLDER/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def render():
    grid = read("selection")
    rates = {r["arm"]: r for r in read("summary") if r["world"] == "primary"}
    contrasts = {r["first"]: r for r in read("contrasts") if r["world"] == "primary"
                 and r["metric"] == "survival" and r["other"] == "simple_veto"}
    dark, muted, teal = "#132f45", "#435e72", "#006958"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1130 598" role="img" '
           'aria-labelledby="title description">',
           '<title id="title">Survival by minimum evidence for starting an extra escape</title>',
           '<desc id="description">Stronger thresholds reduce skipped meals. All finite thresholds '
           'have lower estimated survival than cancellation alone. The chosen one-point threshold '
           'cost 1.33 lives per 10,000 compared with cancellation alone.</desc>',
           '<rect width="1130" height="598" fill="#f8fafc"/>',
           '<g font-family="Arial, sans-serif">']

    def label(x, y, value, size=16, color=dark, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    def pos(delta):
        return round(515+26*delta, 2)

    label(25, 40, "Cancellation alone had the highest survival in the sweep", 29, dark, True)
    label(25, 72, "Held-out results across 128 training seeds  /  All rules accept the same proposed cancellations.", 18, muted)
    label(25, 114, "Minimum gain", 17, dark, True)
    label(25, 138, "to start an escape", 15, muted)
    label(211, 114, "Survivors per 10,000 vs cancellation alone", 17, dark, True)
    for x, top, bottom in ((705, "Extra starts", "per 10,000"), (814, "Skipped feeds", "per 10,000"),
                           (933, "Variety", "among pairs"), (1057, "Persistent", "differences")):
        label(x, 114, top, 16, dark, True, "middle")
        label(x, 138, bottom, 14, muted, False, "middle")
    for i, item in enumerate(grid):
        fill = "#d9f2ea" if item["selected"] == "True" else ("#eef3f6" if i % 2 else "#ffffff")
        svg.append(f'<rect x="14" y="{157+48*i}" width="1102" height="47" fill="{fill}"/>')
    for tick in (-12, -9, -6, -3, 0):
        tone = dark if tick == 0 else "#c4d4dd"
        label(pos(tick), 144, str(tick).replace("-", "−"), 14, muted, False, "middle")
        svg.append(f'<path d="M{pos(tick)} 152V492" stroke="{tone}" stroke-width="1.3"/>')
    for i, item in enumerate(grid):
        arm, y = item["arm"], 180+48*i
        selected = item["selected"] == "True"
        name = "Cancellation only" if arm == "simple_veto" else f'{int(item["basis_points"])/100:g} pp'
        color = teal if selected else dark
        label(25, y+6, name+("   selected" if selected else ""), 17, color, True)
        if arm != "simple_veto":
            r = contrasts[arm]
            d, lo, hi = [1e4*float(r[k]) for k in ("difference", "low", "high")]
            svg.append(f'<path d="M{pos(lo)} {y}H{pos(hi)}" stroke="{color}" '
                       'stroke-width="3.5" stroke-linecap="round"/>')
            svg.append(f'<circle cx="{pos(d)}" cy="{y}" r="5.8" fill="{color}"/>')
            label(613, y+6, f"{d:+.2f}".replace("-", "−"), 17, color, True, "end")
        else:
            label(613, y+6, "Reference", 16, muted, False, "end")
        r = rates[arm]
        for x, k in ((705, "starts"), (814, "skipped"), (933, "diversity"), (1057, "stable")):
            value = float(r[k])
            display = f"{value*1e4:,.1f}" if x < 900 else f"{value*100:.3f}%"
            label(x, y+6, display, 17, color, selected, "middle")
    label(25, 529, "The selected rule requires more than a 1 percentage point (pp) predicted survival gain.", 18, teal, True)
    label(25, 558, "Lines show 98⅓% paired intervals. The sweep is descriptive outside the planned comparisons.", 16, muted)
    label(25, 581, "A skipped attempt is a gather or hunt replaced by an extra crossing. Finding food was never guaranteed.", 16, muted)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (FOLDER/"comparison.svg").write_text(render(), encoding="utf8", newline="\n")

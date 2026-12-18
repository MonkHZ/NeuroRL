"""Small self-contained GitHub figure for the four exploratory contrasts."""

from pathlib import Path


def emotion_effects(contrasts, folder: Path):
    labels = {"relief": "Relief", "frustration": "Frustration", "curiosity": "Curiosity", "liking": "Liking"}
    values = {(r["arm"], r["metric"]): r for r in contrasts
              if r["world"] == "standard" and r["control"] == "retrained"}
    panels = (("survival", "Survival", 2.5), ("diversity", "Different patterns", 9),
              ("stable", "Distinct and persistent", 2))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 400" role="img" '
           'aria-labelledby="title desc">',
           '<title id="title">Effects of the four added signals on survival and diversity</title>',
           '<desc id="desc">Each column has its own scale in percentage points. '
           'Dots are mean changes and lines show paired 95% intervals.</desc>',
           '<rect width="1080" height="400" rx="12" fill="#f7f9f6"/>',
           '<g font-family="Segoe UI,Arial,sans-serif" fill="#163739">']

    def text(x, y, label, font=16, anchor="start", weight=400, color="#163739"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{font}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{label}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" '
                   f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    text(25, 40, "How each signal changed behavior", 26, weight=700)
    text(25, 69, "Change from fast recovery trained without added signals, in percentage points", 17)
    for row, title in enumerate(labels.values()):
        text(25, 181+row*49, title, 18, weight=600)
    for k, (metric, title, limit) in enumerate(panels):
        x = 265+k*305
        text(x+20, 107, title, 18, "middle", 600)
        for offset in (-1, 0, 1):
            xx = x+offset*101
            value = offset*limit
            text(xx, 135, f"{value:+g}" if value else "0", 14, "middle")
            line(xx, 147, xx, 346, "#98aca6" if not offset else "#dae2de")
        for row, name in enumerate(labels):
            r = values[name, metric]
            d, lo, hi = [100*r[key] for key in ("difference", "low", "high")]
            if not -limit <= lo <= d <= hi <= limit:
                raise ValueError("Update axis limits to include the new interval")
            y = 175+row*49
            color = "#006851" if d >= 0 else "#9b4025"
            scale = 101/limit
            line(x+scale*lo, y, x+scale*hi, y, color, 3)
            svg.append(f'<circle cx="{x+scale*d:.2f}" cy="{y}" r="5.5" fill="{color}"/>')
            text(x+169, y+5, f"{d:+.2f}", 16, "end", 600, color)
    text(25, 378, "Dots show paired means. Lines show 95% bootstrap intervals across 96 seeds. Column scales differ.",
         16, color="#465e5b")
    svg.append("</g></svg>")
    (folder/"effects.svg").write_text("\n".join(svg)+"\n", encoding="utf8", newline="\n")

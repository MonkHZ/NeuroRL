"""Create the route-history chart from the frozen study tables."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

FOLDER = Path(__file__).resolve().parents[1]/"results/history"


def read(name):
    with (FOLDER/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def render():
    effects = {(r["other"], r["metric"]): r for r in read("contrasts")
               if r["world"] == "primary" and r["first"] == "history"}
    trust = {(r["world"], r["phase"]): float(r["history"])*100 for r in read("phases")}
    ink, sub, teal, rust, grid = "#132e41", "#435e72", "#006956", "#ad4424", "#d9e3e9"
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 666" role="img" '
             'aria-labelledby="title desc">',
             '<title id="title">How often did the agent trust route history?</title>',
             '<desc id="desc">Acceptance rises when routes become reliable and falls when '
             'they become noisy. The full learner passes all criteria against ignoring history only.</desc>',
             '<rect width="1120" height="666" fill="#f8fafc"/>',
             '<g font-family="Arial, sans-serif">']

    def label(x, y, text, size=16, color=ink, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>')

    def line(x1, y1, x2, y2, color=grid, width=1):
        lines.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{color}" stroke-width="{width}" '
                     'stroke-linecap="round"/>')

    def point(x, y, color, radius=5):
        lines.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')

    def y_pos(v):
        return round(299-(v-52)*45, 2)

    label(28, 40, "The agent changed how often it followed route advice", 29, ink, True)
    label(28, 72, "Share of disputed decisions accepted on separate, matched histories in two opposite transitions", 18, sub)
    xs = (145, 415, 685)
    for tick in (52, 53, 54, 55, 56):
        y = y_pos(tick)
        label(78, y+5, f"{tick}%", 15, sub, False, "end")
        line(93, y, 750, y)
    for mode, color, caption, note, offset in (
            ("change_noisy_fast", teal, "Routes became easier to predict",
             "Noisy, fast flips → clear, slow flips", 21),
            ("change_clear_slow", rust, "Routes became harder to predict",
             "Clear, slow flips → noisy, fast flips", -12)):
        yy = 142 if color == teal else 237
        line(790, yy, 822, yy, color, 4)
        point(806, yy, color)
        label(790, yy+29, caption, 18, color, True)
        label(790, yy+53, note, 16, sub)
        values = [trust[mode, stage] for stage in ("before", "first10", "later")]
        for i in range(2):
            line(xs[i], y_pos(values[i]), xs[i+1], y_pos(values[i+1]), color, 3.5)
        for i, (x, value) in enumerate(zip(xs, values, strict=True)):
            y = y_pos(value)
            point(x, y, color, 6)
            offset_y = offset if i != 2 else (-12 if color == teal else 22)
            label(x, y+offset_y, f"{value:.2f}%", 16, color, True, "middle")
    for x, name in zip(xs, ("Before change", "First 10 turns", "Later turns"), strict=True):
        label(x, 341, name, 17, ink, True, "middle")
    line(28, 370, 1092, 370, "#aec2cc")
    label(28, 408, "Survival and diversity across all eight settings", 24, ink, True)
    label(28, 443, "Full learner compared with", 16, sub, True)
    label(330, 443, "Net survivors per 10,000", 16, sub, True)
    label(799, 443, "Variety (pp)", 16, sub, True, "middle")
    label(924, 443, "Persistent (pp)", 16, sub, True, "middle")
    label(1051, 443, "Passed", 16, sub, True, "middle")
    flags = {r["other"]: r["passed"] == "True" for r in read("decisions")}
    line(402, 456, 402, 581, sub)
    for j, (key, name) in enumerate((("ignore", "Ignoring route history"),
                                      ("always", "Always using history"),
                                      ("context", "Using immediate context"))):
        y = 475+43*j
        label(28, y+6, name, 17, ink, True)
        s = effects[key, "survival"]
        d, lo, hi = (float(s[k])*10000 for k in ("difference", "low", "high"))
        color = teal if d > 0 else rust
        line(round(402+lo*9, 2), y, round(402+hi*9, 2), y, color, 4)
        point(round(402+d*9, 2), y, color, 6)
        label(715, y+6, f"{d:+.2f}".replace("-", "−"), 18, color, True, "end")
        for x, metric in ((799, "diversity"), (924, "stable")):
            diff = 100*float(effects[key, metric]["difference"])
            label(x, y+6, f"{diff:+.3f}".replace("-", "−"), 17, ink, False, "middle")
        label(1051, y+6, "Yes" if flags[key] else "No", 17, teal if flags[key] else rust, True, "middle")
    label(28, 612, "Lines in the lower panel show 98⅓% paired survival intervals. Diversity differences are in percentage points (pp).", 16, sub)
    label(28, 638, "A pass requires a survival gain and both diversity limits. The upper panel is descriptive.", 16, sub)
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (FOLDER/"comparison.svg").write_text(render(), encoding="utf8", newline="\n")

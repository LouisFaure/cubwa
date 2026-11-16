"""Outline the cubwa wordmark in Flux, as cubam's: 90 units per em, default spacing.

uv run --no-project --with fonttools python scripts/wordmark.py "Flux Regular.otf" \\
    docs/_static/logo_light.svg docs/_static/logo_dark.svg
"""

import sys

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

PARTS = [("cu", "#73b301"), ("bwa", None)]  # None: grey, per mode
GREYS = {"light": "#4f4d4c", "dark": "#b0aaa9"}
SCALE = 0.09  # 90 units per em of 1000


def main(font: str, out_light: str, out_dark: str) -> None:
    f = TTFont(font)
    glyphs = f.getGlyphSet()
    cmap = f.getBestCmap()
    bounds = BoundsPen(glyphs)
    paths = []
    x = 0.0
    for text, colour in PARTS:
        pen = SVGPathPen(glyphs, ntos=lambda v: f"{round(v, 2):g}")
        for ch in text:
            g = glyphs[cmap[ord(ch)]]
            t = (SCALE, 0, 0, -SCALE, x, 0)
            g.draw(TransformPen(pen, t))
            g.draw(TransformPen(bounds, t))
            x += g.width * SCALE
        paths.append((colour, pen.getCommands()))
    x0, y0, x1, y1 = bounds.bounds
    label = "".join(text for text, _ in PARTS)
    for out, grey in ((out_light, GREYS["light"]), (out_dark, GREYS["dark"])):
        body = "\n".join(f'    <path fill="{c or grey}" d="{d}"/>' for c, d in paths)
        with open(out, "w") as fh:
            fh.write(
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {x1 - x0:.2f} {y1 - y0:.2f}" '
                f'role="img" aria-label="{label}">\n'
                f'  <g transform="translate({-x0:.2f} {-y0:.2f})">\n{body}\n  </g>\n</svg>\n'
            )


if __name__ == "__main__":
    main(*sys.argv[1:4])

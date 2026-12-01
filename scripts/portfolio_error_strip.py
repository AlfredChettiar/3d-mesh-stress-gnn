"""Render the blind-test peak-error strip (inline SVG) for the portfolio page.

Reads an ensemble validation summary.json written by predict.py and prints an <svg> that uses
the portfolio's CSS classes (svg-grid, svg-tick, svg-data, ...). Signed peak error in percent.

    python scripts/portfolio_error_strip.py results/validation/<run>/summary.json > strip.svg
"""
import json
import sys
from collections import OrderedDict

SHARED_BIAS_CASES = {"case18_Train19", "case14_Train25", "case10_Train419", "case18_Train49"}  # d = 217 mm


def main(path: str) -> str:
    with open(path) as f:
        rows = json.load(f)
    packs: OrderedDict[str, list] = OrderedDict((f"D{i}", []) for i in range(1, 7))
    for r in rows:
        pack = "D" + r["mesh"].split("nafems-d")[1][0]
        packs[pack].append(r)
    W, H, L, R, T, B = 720, 380, 64, 16, 40, 64
    lim = 12.0
    y = lambda e: T + (lim - e) / (2 * lim) * (H - T - B)
    n = len(rows) + len(packs) - 1
    step = (W - L - R) / n
    out = [f'<svg class="strip-svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="strip-t">',
           ('<title id="strip-t">Signed peak-stress error of the four-model Transolver ensemble on 30 blind '
            'test cases, grouped by dataset D1 to D6. All cases fall within plus or minus 10 percent; 25 of 30 '
            'within plus or minus 5 percent.</title>')]
    out.append('<g class="svg-grid">' + "".join(
        f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>' for v in (-10, -5, 0, 5, 10)) + "</g>")
    out.append(f'<rect class="strip-band" x="{L}" width="{W - L - R}" y="{y(5):.1f}" height="{y(-5) - y(5):.1f}"/>')
    out.append(f'<line class="strip-zero" x1="{L}" x2="{W - R}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    out.append('<g class="svg-tick">' + "".join(
        f'<text x="{L - 8}" y="{y(v) + 5:.1f}" text-anchor="end">{v:+d}%</text>'.replace("+0%", "0%")
        for v in (-10, -5, 0, 5, 10)) + "</g>")
    out.append(f'<text class="svg-label" x="{L}" y="22">Peak-stress error vs FEA, blind cases</text>')
    i, bias_x = 0, []
    for pack, rs in packs.items():
        rs.sort(key=lambda r: r["peak_error_pct"])
        x0 = L + (i + 0.5) * step
        for r in rs:
            x = L + (i + 0.5) * step
            e = r["peak_error_pct"]
            cls = "svg-data" if r["trust_grade"] == "HIGH" else "strip-low"
            out.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y(e):.1f}" r="5.5"/>')
            if r["case"].split("__")[0] in SHARED_BIAS_CASES:
                bias_x.append((x, y(e)))
            i += 1
        x1 = L + (i - 0.5) * step
        out.append(f'<text class="strip-pack" x="{(x0 + x1) / 2:.1f}" y="{H - B + 24}" '
                   f'text-anchor="middle">{pack}</text>')
        i += 1
    for x, yy in bias_x:
        out.append(f'<circle class="strip-flag" cx="{x:.1f}" cy="{yy:.1f}" r="9"/>')
    out.append(f'<g class="svg-legend"><circle class="svg-data" cx="{L + 6}" cy="{H - 14}" r="5.5"/>'
               f'<text x="{L + 18}" y="{H - 9}">trust grade HIGH</text>'
               f'<circle class="strip-low" cx="{L + 160}" cy="{H - 14}" r="5.5"/>'
               f'<text x="{L + 172}" y="{H - 9}">LOW</text>'
               f'<circle class="strip-flag" cx="{L + 230}" cy="{H - 14}" r="9"/>'
               f'<text x="{L + 246}" y="{H - 9}">one 217 mm hole geometry, graded HIGH</text></g>')
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    print(main(sys.argv[1]))

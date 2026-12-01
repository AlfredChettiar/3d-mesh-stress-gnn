"""Render the blind-test peak-error strip (inline SVG) for the portfolio page (Figure 7).

Reads a calibrated blind summary (summary_calibrated.json from scripts.calibrate_trust apply) and prints an
<svg> that uses the portfolio's CSS classes (svg-grid, svg-tick, svg-data, strip-*). Per case: signed peak
error [%] as a dot, its calibrated 95 % band as a tinted bar, an open dot for grade LOW and a dashed ring
when the error falls outside the band.

    python scripts/portfolio_error_strip.py results/validation/<run>/summary_calibrated.json > strip.svg
"""
import json
import sys
from collections import OrderedDict

W, H, L, R, T, B = 720, 380, 64, 16, 40, 64
LIM = 12.0  # plotted error range, +/- percent; wider bands are clipped at the plot edge


def y(e: float) -> float:
    e = max(-LIM, min(LIM, e))
    return T + (LIM - e) / (2 * LIM) * (H - T - B)


def main(path: str) -> str:
    with open(path) as f:
        rows = json.load(f)
    if any("peak_band_pct" not in r for r in rows):
        raise SystemExit(f"{path}: no calibrated bands; run scripts.calibrate_trust apply first")
    packs: OrderedDict[str, list] = OrderedDict((f"D{i}", []) for i in range(1, 7))
    for r in rows:
        packs["D" + r["mesh"].split("nafems-d")[1][0]].append(r)
    n = len(rows) + len(packs) - 1
    step = (W - L - R) / n
    inside = sum(abs(r["peak_error_pct"]) <= r["peak_band_pct"] for r in rows)
    low = sum(r["trust_grade"] == "LOW" for r in rows)
    out = [f'<svg class="strip-svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="strip-t">',
           (f'<title id="strip-t">Signed peak-stress error of the four-model Transolver ensemble on {len(rows)} '
            f'blind test cases, grouped by dataset D1 to D6, each with its calibrated 95 percent band. '
            f'{inside} of {len(rows)} cases fall inside their band; the four outside are one 217 mm hole '
            f'geometry, about 8 percent high. {len(rows) - low} cases are graded MEDIUM and {low} LOW.</title>')]
    out.append('<g class="svg-grid">' + "".join(
        f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>' for v in (-10, -5, 0, 5, 10)) + "</g>")
    out.append('<g class="svg-tick">' + "".join(
        f'<text x="{L - 8}" y="{y(v) + 5:.1f}" text-anchor="end">{v:+d}%</text>'.replace("+0%", "0%")
        for v in (-10, -5, 0, 5, 10)) + "</g>")
    out.append(f'<text class="svg-label" x="{L}" y="22">Peak-stress error vs FEA, blind cases</text>')
    bars, dots, flags, labels = [], [], [], []
    i = 0
    for pack, rs in packs.items():
        rs.sort(key=lambda r: r["peak_error_pct"])
        x0 = L + (i + 0.5) * step
        for r in rs:
            x, e, band = L + (i + 0.5) * step, r["peak_error_pct"], r["peak_band_pct"]
            bars.append(f'<rect class="strip-band" x="{x - 5:.1f}" width="10" y="{y(band):.1f}" '
                        f'height="{y(-band) - y(band):.1f}"/>')
            cls = "strip-low" if r["trust_grade"] == "LOW" else "svg-data"
            dots.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y(e):.1f}" r="5.5"/>')
            if abs(e) > band:
                flags.append(f'<circle class="strip-flag" cx="{x:.1f}" cy="{y(e):.1f}" r="9"/>')
            i += 1
        x1 = L + (i - 0.5) * step
        labels.append(f'<text class="strip-pack" x="{(x0 + x1) / 2:.1f}" y="{H - B + 24}" '
                      f'text-anchor="middle">{pack}</text>')
        i += 1
    out += bars
    out.append(f'<line class="strip-zero" x1="{L}" x2="{W - R}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    out += dots + flags + labels
    out.append(f'<g class="svg-legend"><rect class="strip-band" x="{L}" y="{H - 22}" width="10" height="16"/>'
               f'<text x="{L + 16}" y="{H - 9}">calibrated 95% band</text>'
               f'<circle class="svg-data" cx="{L + 184}" cy="{H - 14}" r="5.5"/>'
               f'<text x="{L + 196}" y="{H - 9}">MEDIUM</text>'
               f'<circle class="strip-low" cx="{L + 276}" cy="{H - 14}" r="5.5"/>'
               f'<text x="{L + 288}" y="{H - 9}">LOW</text>'
               f'<circle class="strip-flag" cx="{L + 346}" cy="{H - 14}" r="9"/>'
               f'<text x="{L + 362}" y="{H - 9}">outside its band (217 mm hole)</text></g>')
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    print(main(sys.argv[1]))

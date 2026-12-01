"""Render FEA vs. predicted vs. error contours from predict.py output (prediction.vtu) for the portfolio.

Usage: python -m scripts.render_contours <validation_dir> <case> [<case> ...] --tag NAME
Writes results/figures/contour_<tag>_<case>.png (stresses in MPa).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

from src.io_vtu import read_vtk_xml

LEVELS = 24
CMAP = "viridis"


def render(case_dir: Path, out: Path, label: str) -> None:
    m = read_vtk_xml(case_dir / "prediction.vtu")
    p, pd = m["points"], m["point_data"]
    rep = json.loads((case_dir / "report.json").read_text())
    tri = Triangulation(p[:, 1], p[:, 2], m["connectivity"].reshape(-1, 3))
    fea, pred, err = pd["S1 FEA [MPa]"], pd["S1 predicted [MPa]"], pd["Abs error [MPa]"]
    vmin, vmax = min(fea.min(), pred.min()), max(fea.max(), pred.max())
    fig, ax = plt.subplots(1, 3, figsize=(10, 6.2), constrained_layout=True)
    for a, v, t in ((ax[0], fea, "FEA (ground truth)"), (ax[1], pred, f"{label} prediction")):
        cs = a.tricontourf(tri, v, levels=np.linspace(vmin, vmax, LEVELS), cmap=CMAP)
        a.set_title(t, fontsize=11)
    fig.colorbar(cs, ax=ax[:2], shrink=0.8, label="Max principal stress S1 [MPa]")
    ce = ax[2].tricontourf(tri, err, levels=LEVELS, cmap="magma")
    ax[2].set_title("Absolute error", fontsize=11)
    fig.colorbar(ce, ax=ax[2], shrink=0.8, label="|prediction - FEA| [MPa]")
    for a in ax:
        a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    fig.suptitle(f"{case_dir.name.split('__')[0]}  |  blind test (unseen mesh)  |  field R² {rep['field_R2']:.3f}  |  "
                 f"peak {rep['predicted_peak_S1_MPa']:.0f} vs {rep['fea_peak_S1_MPa']:.0f} MPa ({rep['peak_error_pct']:+.1f} %)",
                 fontsize=11)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("validation_dir")
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--label", default="Transolver")
    a = ap.parse_args()
    for c in a.cases:
        d = next(Path(a.validation_dir).glob(f"{c}*"))
        out = Path("results/figures") / f"contour_{a.tag}_{c}.png"
        render(d, out, a.label)
        print(out, f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()

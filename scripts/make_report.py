"""Render report figures for one dataset into results/<dataset>/figs/.

Usage: python3 -m scripts.make_report --dataset d1
All stresses in MPa, lengths in mm, d/W dimensionless.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402

from src.dataset import load_pack  # noqa: E402
from src.geometry import fit_frame, hole_ring_count  # noqa: E402
from src.model import PlateSurrogate  # noqa: E402
from src.physics import heywood_ktn, sigma_nom  # noqa: E402

DPI = 150
FONT_SIZE = 10.5
BLUE, ORANGE, GRAY, DARK = "#2a6fbb", "#e8833a", "#8a8f98", "#222222"
GRID_COLOR = "#e3e5e8"
LB_D1_OVERALL = 0.989        # leaderboard best, D1 overall score (-)
LB_D1_GLOBAL = 0.983         # leaderboard best, D1 global score (-)
LB_TRANSFORMER_S = 1052.0    # Two-Stream Transformer training time, A10G-class GPU (s)
LB_MGN_D6_S = 34745.0        # MeshGraphNet training time on D6 (s)
PLATE = {"W_mm": 300.0, "L_mm": 600.0, "t_mm": 5.0, "F_N": 1e5, "offset_w_mm": 0.0, "offset_z_mm": 0.0}
N_CURVE = 60                 # points on model Ktn curves (-)
Z95 = 1.96                   # two-sided 95 % normal quantile (-)
LEVELS_P = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
Z_P = np.array([0.674, 0.842, 1.036, 1.282, 1.645, 1.960, 2.576])
NODE_STRIDE = 5              # nodal subsample for calibration (-)
N_CONTOUR_LEVELS = 24
CLIP_PCT = 99.5              # colour-scale clip percentile for error / half-width panels (%)
POD_PLOT_EXTRA = 3          # modes shown beyond the kept count (-)
TICKS = 4                    # max colourbar ticks (-)
METHOD_LABELS = {
    "podgp": "POD-GP (ours)", "podgp_fieldpeak": "POD-GP, field peak",
    "podgp_peakmatch": "POD-GP, peak-matched", "B0_kirsch_heywood": "Kirsch + Heywood (analytic)",
    "B1_nearest": "Nearest case", "B2_idw": "Inverse-distance interp.",
}
FIG_ORDER = ["01_pod_energy", "02_peak_accuracy", "03_ktn_vs_dw", "04_r2_per_case", "05_baselines",
             "07_error_hist", "08_calibration", "10_timing"]
CONTOUR_NAMES = ["06_contours_best", "06_contours_median", "06_contours_worst"]
SHEET_WIDTH_PX = 2400


def style() -> None:
    """Global matplotlib style: white background, 10-11 pt fonts, light grid."""
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": FONT_SIZE, "axes.titlesize": 11, "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE, "legend.fontsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID_COLOR, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.constrained_layout.use": True,
    })


def save(fig: plt.Figure, out: Path, name: str) -> None:
    """Save a figure as PNG at DPI and close it."""
    fig.savefig(out / f"{name}.png", dpi=DPI)
    plt.close(fig)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV into a list of row dicts (strings)."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fig_pod(m: dict, out: Path) -> None:
    """Cumulative POD energy (-) vs mode number."""
    e = np.asarray(m["pod_energy"])[: m["n_modes"] + POD_PLOT_EXTRA]
    k = np.arange(1, e.size + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(k, np.maximum(1.0 - e, 1e-16), "o-", color=BLUE, ms=4)
    ax.axvline(m["n_modes"], color=ORANGE, ls="--")
    ax.text(m["n_modes"] - 0.4, 0.3, f"{m['n_modes']} modes kept", color=DARK, ha="right", transform=ax.get_xaxis_transform())
    ax.set_xlabel("POD mode number (-)")
    ax.set_ylabel("Residual energy 1 - cumulative (-)")
    ax.set_title("POD spectrum of S1 field: residual energy (dimensionless)")
    save(fig, out, "01_pod_energy")


def fig_acc(rows: list[dict], feat: str, out: Path) -> None:
    """LOO peak accuracy (%) per case sorted by d/W."""
    rows = sorted(rows, key=lambda r: float(r[feat]))
    x = [float(r[feat]) for r in rows]
    acc = np.array([float(r["acc_peak"]) for r in rows]) * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(x)), acc, color=BLUE, width=0.7)
    ax.axhline(LB_D1_GLOBAL * 100, color=ORANGE, ls="--", label="Leaderboard best D1 global (98.3 %)")
    ax.set_xticks(range(len(x)), [f"{v:.2f}" for v in x], rotation=60)
    ax.set_ylim(min(acc.min(), 96.0) - 0.5, 100.2)
    ax.set_xlabel("d/W (-), cases sorted")
    ax.set_ylabel("Peak S1 accuracy (%)")
    ax.set_title("Leave-one-out peak S1 accuracy per case (%)")
    ax.legend(loc="lower right")
    save(fig, out, "02_peak_accuracy")


def fig_ktn(m: dict, model: PlateSurrogate, rows: list[dict], cases: list, feat: str, out: Path) -> None:
    """FEA Ktn (-) vs d/W coloured by hole-edge node count, with Heywood and model curves."""
    by = {c.name: c for c in cases}
    dw = np.array([float(r[feat]) for r in rows])
    kt = np.array([float(r["true_ktn"]) for r in rows])
    nn = np.array([hole_ring_count(by[r["case"]].points, fit_frame(by[r["case"]].points, by[r["case"]].params))
                   for r in rows])
    x = np.linspace(dw.min(), dw.max(), N_CURVE)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(x, heywood_ktn(x), color=GRAY, ls=":", lw=2, label="Heywood 2+(1-d/W)$^3$")
    for md, col, tag in ((model.m_lo, BLUE, "coarse"), (model.m_hi, ORANGE, "fine")):
        res = [model.predict_grid({"d_mm": v * PLATE["W_mm"], **PLATE}, md) for v in x]
        k = np.array([r[2] for r in res]).ravel()
        ks = np.array([r[3] for r in res]).ravel()
        band = Z95 * ks * m["calib_peak"]
        ax.plot(x, k, color=col, lw=2, label=f"Model, {tag} mesh ({np.exp(md):.0f} nodes)")
        ax.fill_between(x, k - band, k + band, color=col, alpha=0.2, lw=0)
    sc = ax.scatter(dw, kt, c=nn, cmap="viridis", s=45, edgecolor="white", lw=0.8, zorder=5)
    fig.colorbar(sc, ax=ax, label="Hole-edge nodes (-)")
    ax.set_xlabel("d/W (-)")
    ax.set_ylabel("Ktn, net-section (-)")
    ax.set_title("Ktn depends on mesh density at the hole:\nthe model learns the FEA discretisation bias (-)")
    ax.legend(loc="upper right")
    save(fig, out, "03_ktn_vs_dw")


def fig_r2(rows: list[dict], feat: str, out: Path) -> None:
    """LOO nodal R2 (-) per case vs d/W."""
    dw = np.array([float(r[feat]) for r in rows])
    r2 = np.array([float(r["r2"]) for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(dw, r2, color=BLUE, s=45, zorder=3)
    ax.axhline(r2.mean(), color=ORANGE, ls="--", label=f"Mean {r2.mean():.4f}")
    ax.set_ylim(0.99, 1.0005)
    ax.set_xlabel("d/W (-)")
    ax.set_ylabel("Nodal R$^2$ (-)")
    ax.set_title("Leave-one-out nodal R$^2$ of S1 per case (-)")
    ax.legend(loc="lower right")
    save(fig, out, "04_r2_per_case")


def fig_baselines(path: Path, out: Path) -> None:
    """Grouped horizontal bars of overall / global / field scores (-) per method."""
    rows = read_csv(path)[::-1]
    y = np.arange(len(rows))
    h = 0.26
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, (key, col) in enumerate((("overall", BLUE), ("global", ORANGE), ("field", GRAY))):
        ax.barh(y + (j - 1) * h, [float(r[key]) for r in rows], h * 0.9, color=col, label=key)
    ax.axvline(LB_D1_OVERALL, color=DARK, ls="--", lw=1.2)
    ax.text(LB_D1_OVERALL, len(rows) - 0.35, " leaderboard best\n D1 overall 0.989", fontsize=9, va="top")
    ax.set_yticks(y, [METHOD_LABELS.get(r["method"], r["method"]) for r in rows])
    ax.set_xlim(0.78, 1.002)
    ax.set_xlabel("Score (-)")
    ax.set_title("LOO scores vs baselines (dimensionless, higher is better)")
    ax.legend(loc="lower left")
    save(fig, out, "05_baselines")


def fig_contours(cases: list, preds, calib: float, rows: list[dict], feat: str, out: Path) -> None:
    """1x4 contour panels (MPa) for best / median / worst case by LOO R2."""
    idx = {c.name: i for i, c in enumerate(cases)}
    order = sorted(rows, key=lambda r: float(r["r2"]))
    picks = {"06_contours_worst": order[0], "06_contours_median": order[len(order) // 2],
             "06_contours_best": order[-1]}
    for name, r in picks.items():
        i = idx[r["case"]]
        c = cases[i]
        pred, std = preds[f"{i}_pred"].astype(float), preds[f"{i}_std"].astype(float)
        u, v = c.points[:, 1], c.points[:, 2]
        tri = mtri.Triangulation(u, v, c.tris)
        err, hw = np.abs(pred - c.s1), Z95 * std * calib
        vmax = max(c.s1.max(), pred.max())
        lv = np.linspace(min(c.s1.min(), pred.min()), vmax, N_CONTOUR_LEVELS)
        fields = [(c.s1, "FEA S1 (MPa)", lv, "viridis"), (pred, "LOO prediction S1 (MPa)", lv, "viridis"),
                  (err, "|error| (MPa)", np.linspace(0, max(np.percentile(err, CLIP_PCT), 1e-9), N_CONTOUR_LEVELS), "magma_r"),
                  (hw, "95 % half-width (MPa)", np.linspace(0, max(np.percentile(hw, CLIP_PCT), 1e-9), N_CONTOUR_LEVELS), "magma_r")]
        fig, axs = plt.subplots(1, 4, figsize=(15, 7.5), constrained_layout=True)
        cfs: list = []
        for k, (ax, (f, t, levels, cm)) in enumerate(zip(axs, fields)):
            cf = ax.tricontourf(tri, f, levels=levels, cmap=cm, extend="both")
            cfs.append(cf)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_title(t)
            ax.set_xlabel("u, width (mm)")
            if k == 0:
                ax.set_ylabel("v, length (mm)")
            if k != 0 and k != 1:
                cb = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.03, shrink=0.9, label="MPa")
            elif k == 1:
                cb = fig.colorbar(cf, ax=axs[:2], orientation="horizontal", pad=0.03, shrink=0.5, label="MPa")
            else:
                continue
            cb.locator = matplotlib.ticker.MaxNLocator(TICKS)
            cb.update_ticks()
        pk_err = (1.0 - float(r["acc_peak"])) * 100
        fig.suptitle(f"{c.name}: d/W={float(r[feat]):.3f}, R$^2$={float(r['r2']):.4f}, "
                     f"peak error {pk_err:.2f} % (stresses in MPa)", fontsize=12)
        save(fig, out, name)


def fig_errhist(cases: list, preds, out: Path) -> None:
    """Histogram of nodal LOO error / sigma_nom (-) over all cases."""
    e = np.concatenate([(preds[f"{i}_pred"].astype(float) - c.s1) / sigma_nom(c.params)
                        for i, c in enumerate(cases)])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(e, bins=80, color=BLUE)
    ax.set_yscale("log")
    ax.set_xlabel("(pred - FEA) / sigma_nom (-)")
    ax.set_ylabel("Node count (-)")
    ax.set_title("Nodal LOO error normalised by net-section stress (-)")
    save(fig, out, "07_error_hist")


def fig_calib(cases: list, preds, calib: float, out: Path) -> None:
    """Expected vs observed coverage (-) of the calibrated predictive intervals."""
    err = np.concatenate([np.abs(preds[f"{i}_pred"][::NODE_STRIDE].astype(float) - c.s1[::NODE_STRIDE])
                          for i, c in enumerate(cases)])
    sd = np.concatenate([preds[f"{i}_std"][::NODE_STRIDE].astype(float) for i in range(len(cases))]) * calib
    obs = np.array([np.mean(err <= z * sd) for z in Z_P])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0.4, 1], [0.4, 1], color=GRAY, ls="--", label="Ideal")
    ax.plot(LEVELS_P, obs, "o-", color=BLUE, label="Observed")
    ax.set_xlabel("Nominal coverage (-)")
    ax.set_ylabel("Observed coverage (-)")
    ax.set_title("Calibration of nodal intervals (dimensionless)")
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    save(fig, out, "08_calibration")


def fig_timing(m: dict, out: Path) -> None:
    """Training-time comparison (s, log x)."""
    ours = m["prep_time_s"] + m["train_time_s"]
    labels = ["Ours: POD-GP\n(2 vCPU laptop VM, no GPU)", "Two-Stream Transformer\n(D1, A10G-class GPU)",
              "MeshGraphNet (D6)"]
    vals = [ours, LB_TRANSFORMER_S, LB_MGN_D6_S]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(labels[::-1], vals[::-1], color=[GRAY, GRAY, BLUE], height=0.55)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 2e5)
    for yi, v in enumerate(vals[::-1]):
        ax.text(v * 1.15, yi, f"{v:,.1f} s" if v < 100 else f"{v:,.0f} s", va="center")
    ax.set_xlabel("Training time (s, log scale)")
    ax.set_title("Training time (s)")
    save(fig, out, "10_timing")


def contact_sheet(figdir: Path) -> None:
    """Tile all figures into contact_sheet.png (~SHEET_WIDTH_PX px wide)."""
    ncol = 3
    imgs = [plt.imread(figdir / f"{n}.png") for n in FIG_ORDER]
    rows = [imgs[i:i + ncol] for i in range(0, len(imgs), ncol)]
    rows += [[plt.imread(figdir / f"{n}.png")] for n in CONTOUR_NAMES]
    heights = [SHEET_WIDTH_PX / sum(im.shape[1] / im.shape[0] for im in r) for r in rows]
    fig = plt.figure(figsize=(SHEET_WIDTH_PX / DPI, sum(heights) / DPI), facecolor="white", layout="none")
    ytop = 1.0
    for r, h in zip(rows, heights):
        x0, hf = 0.0, h / sum(heights)
        asp_sum = sum(im.shape[1] / im.shape[0] for im in r)
        for im in r:
            wf = (im.shape[1] / im.shape[0]) / asp_sum
            ax = fig.add_axes([x0, ytop - hf, wf, hf])
            ax.imshow(im)
            ax.axis("off")
            x0 += wf
        ytop -= hf
    fig.savefig(figdir / "contact_sheet.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="d1")
    a = ap.parse_args()
    res = Path("results") / a.dataset
    out = res / "figs"
    out.mkdir(parents=True, exist_ok=True)
    style()
    m = json.load(open(res / "metrics.json"))
    rows = read_csv(res / "loocv_cases.csv")
    feat = m["features"][0]
    cases = load_pack("", cache=f"data/{a.dataset}/cache.npz")
    preds = np.load(res / "loocv_preds.npz")
    model = PlateSurrogate.load(str(res / "model.npz"))
    fig_pod(m, out)
    fig_acc(rows, feat, out)
    fig_ktn(m, model, rows, cases, feat, out)
    fig_r2(rows, feat, out)
    fig_baselines(res / "baselines.csv", out)
    fig_contours(cases, preds, m["calib_field"], rows, feat, out)
    fig_errhist(cases, preds, out)
    fig_calib(cases, preds, m["calib_field"], out)
    fig_timing(m, out)
    contact_sheet(out)


if __name__ == "__main__":
    main()

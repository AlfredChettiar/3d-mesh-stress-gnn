"""Leave-one-out validation (with baselines), uncertainty calibration and final fit for one pack.

Usage: python -m scripts.train_eval --dataset d1 [--features d/W ...] [--loo full|warm] [--seed 0]
Writes results/<dataset>/: metrics.json, loocv_cases.csv, baselines.csv, model.npz, loocv_preds.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.dataset import Case, load_pack
from src.geometry import NS, NT, fit_frame, grid_lookup, to_reference
from src.metrics import aggregate, case_metrics
from src.model import PlateSurrogate, SurrogateConfig, snapshot
from src.physics import complete_params, features, heywood_ktn, kirsch_s1, sigma_nom

PACKS = {f"d{i}": next((q for q in (f"train/nafems-d{i}-train-v1/plate-with-hole-nafems-d{i}-train-v1",
                                    f"train/plate-with-hole-nafems-d{i}-train-v1") if Path(q).exists()),
                       f"train/plate-with-hole-nafems-d{i}-train-v1") for i in range(1, 7)}
DEFAULT_FEATURES = {"d1": ("d/W",), "d2": ("d/W",), "d3": ("d/W", "L/W"), "d4": ("d/W",),
                    "d5": ("d/W", "ow/W", "oz/L"), "d6": ("d/W", "L/W", "ow/W", "oz/L")}
KTN_PACKS = {"d1", "d2", "d3", "d4"}
DEFAULT_K_FEATURES = {"d5": ("d/W", "R/e", "oz/L"), "d6": ("d/W", "L/W", "R/e", "oz/L")}
VARIANTS = {"podgp": ("gp", False), "podgp_fieldpeak": ("field", False), "podgp_peakmatch": ("gp", True)}


def kirsch_baseline(c: Case) -> tuple[np.ndarray, float]:
    """B0: Kirsch infinite-plate field scaled so its peak equals the Heywood finite-width peak."""
    p = complete_params(c.params)
    f = fit_frame(c.points, p)
    du, dv = c.points[:, f.iu] - f.cu, c.points[:, f.iv] - f.cv
    peak = float(heywood_ktn(p["d_mm"] / p["W_mm"])) * sigma_nom(p)
    s1 = kirsch_s1(np.maximum(np.hypot(du, dv), f.R), np.arctan2(du, dv), f.R, peak / 3.0)
    return s1, peak


def grid_baseline(c: Case, Q: np.ndarray, K: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
    """B1/B2: weighted combination of training q-grids and K values (weights sum to 1)."""
    p = complete_params(c.params)
    sn = sigma_nom(p)
    sig, th = to_reference(c.points, fit_frame(c.points, p))
    q = (w @ Q).reshape(NS, NT)
    return grid_lookup(q, sig, th) * sn, float(w @ K) * sn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(PACKS))
    ap.add_argument("--features", nargs="*")
    ap.add_argument("--k-features", nargs="*", help="inputs of the peak/Kt head (default per pack)")
    ap.add_argument("--loo", default="full", choices=["full", "warm"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prior", action="store_true", help="learn residual on Kirsch/Heywood prior field")
    ap.add_argument("--tag", default="", help="suffix for the results folder (experiments)")
    a = ap.parse_args()
    out = Path("results") / (a.dataset + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    feats = tuple(a.features) if a.features else DEFAULT_FEATURES[a.dataset]
    has_ktn = a.dataset in KTN_PACKS

    t0 = time.time()
    cases = load_pack(PACKS[a.dataset], cache=f"data/{a.dataset}/cache.npz")
    snaps = np.stack([snapshot(c) for c in cases])
    t_prep = time.time() - t0
    P = [complete_params(c.params) for c in cases]
    X = np.stack([features(p, feats) for p in P])
    Kall = np.array([c.peak / sigma_nom(p) for c, p in zip(cases, P)])
    kfeats = tuple(a.k_features) if a.k_features else DEFAULT_K_FEATURES.get(a.dataset)
    cfg = SurrogateConfig(feature_keys=feats, k_feature_keys=kfeats, seed=a.seed, prior=a.prior)
    t0 = time.time()
    full = PlateSurrogate(cfg).fit(cases, snaps)
    t_fit = time.time() - t0
    init = full.gp_thetas() if a.loo == "warm" else None
    cfg_fold = replace(cfg, gp_iters=60) if a.loo == "warm" else cfg
    span = np.where(X.max(0) > X.min(0), X.max(0) - X.min(0), 1.0)

    rows: dict[str, list[dict]] = {k: [] for k in list(VARIANTS) + ["B0_kirsch_heywood", "B1_nearest", "B2_idw"]}
    zf, zp, preds = [], [], {}
    n = len(cases)
    for i, c in enumerate(cases):
        tr = [j for j in range(n) if j != i]
        m = PlateSurrogate(replace(cfg_fold)).fit([cases[j] for j in tr], snaps[tr], init=init)
        tk = c.ktn if has_ktn else None
        for name, (src, pm) in VARIANTS.items():
            m.cfg.peak_source, m.cfg.peak_match = src, pm
            pr = m.predict(c.points, c.params)
            rows[name].append(case_metrics(pr.s1, c.s1, pr.peak, c.peak, pr.ktn if has_ktn else None, tk))
            if name == "podgp":
                zf.append(np.abs(pr.s1 - c.s1)[::5] / np.maximum(pr.s1_std[::5], 1e-9))
                zp.append(abs(pr.peak - c.peak) / max(pr.peak_std, 1e-9))
                preds[f"{i}_pred"], preds[f"{i}_std"] = pr.s1.astype(np.float32), pr.s1_std.astype(np.float32)
        sn = sigma_nom(P[i])
        for name, (s1, pk) in {
            "B0_kirsch_heywood": kirsch_baseline(c),
            "B1_nearest": grid_baseline(c, snaps[tr], Kall[tr], np.eye(n - 1)[int(np.argmin(
                np.abs((X[tr] - X[i]) / span).sum(1)))]),
            "B2_idw": grid_baseline(c, snaps[tr], Kall[tr], (lambda d: (1 / d ** 2) / (1 / d ** 2).sum())(
                np.linalg.norm((X[tr] - X[i]) / span, axis=1) + 1e-9)),
        }.items():
            rows[name].append(case_metrics(s1, c.s1, pk, c.peak, pk / sn if has_ktn else None, tk))
        print(f"fold {i + 1}/{n} {c.name}: R2={rows['podgp'][-1]['r2']:.5f} "
              f"acc_peak={rows['podgp'][-1]['acc_peak']:.5f}", flush=True)

    agg = {k: aggregate(v) for k, v in rows.items()}
    best = max(VARIANTS, key=lambda k: agg[k]["overall"])
    zf_all = np.concatenate(zf)
    calib_field = float(np.quantile(zf_all, 0.95) / 1.96)
    calib_peak = float(max(np.quantile(zp, 0.95), 1e-6) / 1.96)
    cov_field = float(np.mean(zf_all / calib_field <= 1.96))
    cov_peak = float(np.mean(np.array(zp) / calib_peak <= 1.96))

    src, pm = VARIANTS[best]
    final = PlateSurrogate(replace(cfg, peak_source=src, peak_match=pm)).fit(cases, snaps)
    final.calib_field, final.calib_peak = calib_field, calib_peak
    final.provenance = {"benchmark": f"nafems-{a.dataset}", "cases": [c.name for c in cases],
                        "loocv_overall": agg[best]["overall"], "created": time.strftime("%Y-%m-%d")}
    final.save(out / "model.npz")
    t1 = time.time()
    final.predict(cases[0].points, cases[0].params)
    t_inf = time.time() - t1

    np.savez_compressed(out / "loocv_preds.npz", **preds)
    keys = ["r2", "mae", "rmse", "me", "ae_in_peak", "ae_at_peak", "acc_peak", "acc_ktn"]
    with open(out / "loocv_cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case"] + list(feats) + ["true_peak", "true_ktn"] + keys)
        for i, c in enumerate(cases):
            w.writerow([c.name] + list(X[i]) + [c.peak, c.ktn] + [rows[best][i][k] for k in keys])
    with open(out / "baselines.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "overall", "global", "field", "mae_MPa", "ae_in_peak_MPa", "worst_r2"])
        for k, v in agg.items():
            w.writerow([k, v["overall"], v["global"], v["field"], v["mae"], v["ae_in_peak"], v["worst_r2"]])
    metrics = {"dataset": a.dataset, "n_cases": n, "features": feats, "k_features": kfeats, "prior": a.prior, "n_modes": len(final.gps),
               "loo": a.loo, "chosen_variant": best, "prep_time_s": t_prep, "train_time_s": t_fit,
               "inference_time_s": t_inf, "calib_field": calib_field, "calib_peak": calib_peak,
               "coverage95_field": cov_field, "coverage95_peak": cov_peak, "loocv": agg,
               "pod_energy": final.energy_curve[:30].tolist(),
               "gp_k_lengthscales": final.gp_k.ell.tolist()}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n{'method':22s} overall  global   field    MAE[MPa] AEpeak[MPa]")
    for k, v in agg.items():
        print(f"{k:22s} {v['overall']:.5f}  {v['global']:.5f}  {v['field']:.5f}  {v['mae']:.3f}    {v['ae_in_peak']:.3f}")
    print(f"chosen={best} modes={len(final.gps)} fit={t_fit:.1f}s infer={t_inf:.2f}s "
          f"calib(field,peak)=({calib_field:.2f},{calib_peak:.2f}) coverage95(field,peak)=({cov_field:.3f},{cov_peak:.3f})")


if __name__ == "__main__":
    main()

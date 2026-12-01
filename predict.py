"""Apply a trained mesh surrogate to any plate mesh and write HyperView files. Standalone: not used by training.

Usage (Windows: predict.bat ...):
  python predict.py --case train/plate-with-hole-nafems-d4-train-v1/cases/case3_Train412
  python predict.py --mesh my_plate.vtu --load-N 100000 --thickness-mm 5 [--load-axis z]
  [--model runs/d1/transolver/seed0/model.pt] [--out predictions]
Writes predictions/<case>__<model>/: model.fem + results.hwascii (HyperView), prediction.vtu (ParaView),
report.md / report.json (accuracy vs FEA when the mesh carries FEA results, plus input-range checks).
Units: mm, N, MPa.
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.dataset import FIELD, read_yml_scalars
from src.export_hw import write_fem, write_hwascii
from src.io_vtu import read_vtk_xml, triangulate, write_vtu
from src.meshdata import build_features, tension_sample
from src.metrics import case_metrics
from src.nn.data import SPLITS, blind_test_cases, geometry_key, load_samples
from src.nn.models import build_model
from src.trust import TrustConfig, ensemble_stamp, grade, peak_band_pct

def latest_model(pattern: str = "runs/*/*/*/model.pt") -> str:
    """Most recently trained checkpoint (smoke runs excluded)."""
    c = [p for p in Path(".").glob(pattern) if "smoke" not in str(p)]
    return str(max(c, key=lambda p: p.stat().st_mtime)) if c else ""
AXES = {"x": 0, "y": 1, "z": 2}


def load_model(path: Path) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = build_model(cfg["model"], ck["in_dim"], **cfg["model_kw"])
    m.load_state_dict(ck["state"])
    return m.eval(), ck


@functools.lru_cache(maxsize=4)
def training_ranges(run_dir: Path, packs: tuple[str, ...]) -> dict:
    """Input ranges seen in training (thickness, plate size, node count) for the out-of-range check."""
    mfile = run_dir / "metrics.json"
    names = set(json.loads(mfile.read_text())["train_cases"]) if mfile.exists() else None
    rows = [s for pk in packs for s in load_samples(pk) if names is None or s["name"] in names]
    t = [s["params"]["t_mm"] for s in rows]
    lref = [s["l_ref"] for s in rows]
    n = [s["n"] for s in rows]
    return {"thickness_mm": (min(t), max(t)), "plate_diag_mm": (min(lref), max(lref)), "nodes": (min(n), max(n)),
            "n_train_cases": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src_ = ap.add_mutually_exclusive_group(required=True)
    src_.add_argument("--list-blind", action="store_true", help="list blind-test cases (never used in training/selection)")
    src_.add_argument("--blind", help="validate on all blind-test cases of these packs, e.g. d1,d4")
    src_.add_argument("--val", help="run on the VALIDATION cases of these packs (only to calibrate the trust grade)")
    src_.add_argument("--case", help="NAFEMS case folder (<name>.vtu + case_data.yml)")
    src_.add_argument("--mesh", help=".vtu/.vtp shell mesh (needs --load-N and --thickness-mm)")
    ap.add_argument("--load-N", type=float)
    ap.add_argument("--thickness-mm", type=float)
    ap.add_argument("--load-axis", default="z", choices=list(AXES))
    ap.add_argument("--model", nargs="+", default=None,
                    help="one checkpoint, or several (ensemble: mean + spread); default: most recently trained model")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--calibration", default="auto",
                    help="trust_calibration.json; 'auto' = results/calibration/<ensemble>/trust_calibration.json, "
                         "'none' = spread only")
    a = ap.parse_args()

    if a.list_blind:
        for pk, name, folder in blind_test_cases():
            print(f"{pk}  {name:18s} {folder}")
        return
    paths = [Path(p) for p in (a.model or [latest_model()])]
    members = [load_model(p) for p in paths]
    model, ck, model_path = members, members[0][1], paths[0]
    a.cal = load_calibration(a.calibration, str(model_path)) if len(members) > 1 else None
    if a.blind or a.val:
        packs_ = (a.blind or a.val).split(",")
        rows = []
        for pk, name, folder in blind_test_cases("test" if a.blind else "val"):
            if pk in packs_:
                rows.append(predict_case(Path(folder), None, a, model, ck, model_path))
        write_summary(Path(a.out), rows, model_path, "test" if a.blind else "val")
        return
    rep = predict_case(Path(a.case) if a.case else None, Path(a.mesh) if a.mesh else None, a, model, ck, model_path)
    if rep is None:
        ap.error("load and thickness unknown: pass --load-N and --thickness-mm")


def load_calibration(arg: str, model_path: str) -> dict | None:
    """Fitted trust floor for this ensemble, or None (spread-only band). Refuses another ensemble's file."""
    if arg == "none":
        return None
    stamp = ensemble_stamp(model_path)
    path = Path(f"results/calibration/{stamp}/trust_calibration.json") if arg == "auto" else Path(arg)
    if not path.exists():
        if arg != "auto":
            raise SystemExit(f"calibration file not found: {path}")
        print(f"note: no trust calibration for ensemble {stamp}; grade uses the ensemble spread only")
        return None
    cal = json.loads(path.read_text())
    if cal["ensemble"] != stamp:
        raise SystemExit(f"{path} was fitted for ensemble {cal['ensemble']}, not {stamp}")
    return {**cal, "path": str(path)}


def write_summary(out: Path, rows: list[dict], model_path: Path, role: str = "test") -> None:
    """Table of all validation cases (validation/<run>/summary.md + summary.json)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    kind = "blind" if role == "test" else "validation"
    lines = [f"# {kind.capitalize()} cases, `{model_path}`", "",
             ("Cases never used for training or model selection (mesh-grouped split, data/splits.json)." if role == "test"
              else "VALIDATION cases (used for checkpoint selection): for trust calibration only, not a blind test."), "",
             "| case | nodes | load N | FEA peak MPa | predicted peak MPa | peak error % | field R² | MAE MPa | ens. spread % | trust | warnings |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['nodes']:,} | {r['load_N']:g} | {r.get('fea_peak_S1_MPa', float('nan')):.2f} | "
                     f"{r['predicted_peak_S1_MPa']:.2f} | {r.get('peak_error_pct', float('nan')):+.2f} | "
                     f"{r.get('field_R2', float('nan')):.4f} | {r.get('MAE_MPa', float('nan')):.2f} | {r['peak_spread_pct']:.1f} | {r['trust_grade']} | "
                     f"{len(r['warnings'])} |")
    if rows:
        r2 = [r["field_R2"] for r in rows if "field_R2" in r]
        pe = [abs(r["peak_error_pct"]) for r in rows if "peak_error_pct" in r]
        lines += ["", f"**Mean field R² {np.mean(r2):.4f}, mean |peak error| {np.mean(pe):.2f} % over {len(rows)} {kind} cases.**"]
    lines += ["", "Each case folder holds model.fem + results.hwascii (HyperView), prediction.vtu and report.md."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def predict_case(case_dir: Path | None, mesh: Path | None, a, model, ck: dict, model_path: Path) -> dict | None:
    """Predict one mesh, write HyperView/ParaView files and a report; returns the report dict."""
    meta: dict = {}
    if case_dir is not None:
        meta = read_yml_scalars(case_dir / "case_data.yml")
        mesh_path = case_dir / f"{meta.get('nafems_case', '')}.vtu"
        mesh_path = mesh_path if mesh_path.exists() else next(case_dir.glob("*.vtu"))
        name = case_dir.name
    else:
        mesh_path, name = mesh, mesh.stem
    load_N = a.load_N if a.load_N is not None else meta.get("F_N")
    t_mm = a.thickness_mm if a.thickness_mm is not None else meta.get("t_mm")
    if load_N is None or t_mm is None:
        return None

    m = read_vtk_xml(mesh_path)
    pts, tris = m["points"], triangulate(m["connectivity"], m["offsets"], m["types"])
    truth = m["point_data"].get(FIELD)
    sample = tension_sample(name, pts, tris, load_N, t_mm, AXES[a.load_axis])
    feats = build_features(sample)

    cfg = ck["config"]
    t0 = time.time()
    preds = []
    with torch.no_grad():
        for mdl, ckm in model:                                  # ensemble members (1 = single model)
            out = mdl(torch.from_numpy(feats.x), torch.from_numpy(feats.edges), torch.from_numpy(feats.edge_attr))
            preds.append((out[:, 0].double().numpy() * ckm["std"] + ckm["mean"]) * feats.sigma_ref)
    P = np.stack(preds)
    s1, s1_std = P.mean(0), P.std(0)
    infer_s = time.time() - t0
    n_mem = len(preds)
    i_pk = int(np.argmax(s1))
    peak_members = P.max(1)
    peak_spread_pct = float(100 * peak_members.std() / s1[i_pk]) if n_mem > 1 else float("nan")

    packs = [f"d{i}" for i in range(1, 7)] if cfg["pack"] == "all" else cfg["pack"].split(",")
    rng = training_ranges(model_path.parent, tuple(packs))     # cached: loaded once per run
    lref = float(np.linalg.norm(np.ptp(pts, axis=0)))
    checks = {"thickness_mm": t_mm, "plate_diag_mm": lref, "nodes": len(pts)}
    warnings = [f"{k} = {v:.4g} is outside the training range {rng[k][0]:.4g} - {rng[k][1]:.4g}"
                for k, v in checks.items() if not rng[k][0] * 0.98 <= v <= rng[k][1] * 1.02]
    # leak check by GEOMETRY (packs share meshes, e.g. D1/D2/D4 differ only in load or thickness)
    mfile = model_path.parent / "metrics.json"
    roles = json.loads(SPLITS.read_text())["cases"] if SPLITS.exists() else {}
    geo = {v["geometry"]: (pk, n) for pk, d in roles.items() for n, v in d.items()}
    seen = {}
    if mfile.exists():
        r = json.loads(mfile.read_text())
        for role_name, key in (("TRAINING", "train_cases"), ("VALIDATION (checkpoint selection)", "val_cases")):
            for n in r.get(key, []):
                for pk in packs:
                    if n in roles.get(pk, {}):
                        seen[roles[pk][n]["geometry"]] = (role_name, pk, n)
    g = geometry_key(feats.x, feats.l_ref)
    if g in seen:
        role_name, pk, n = seen[g]
        warnings.append(f"this exact mesh was in the model's {role_name} set ({pk} {n}) - not a blind test")
    status = "seen" if g in seen else "unseen by this model"

    run = model_path.parent.name
    out_dir = Path(a.out) / f"{name}__{cfg['model']}_{cfg['pack']}_{run}" if n_mem == 1 else Path(a.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = {"S1 predicted [MPa]": s1}
    if n_mem > 1:
        fields["S1 ensemble 95% band [MPa]"] = 1.96 * s1_std
    cal = getattr(a, "cal", None)
    tcfg = TrustConfig(**{k: cal[k] for k in ("z", "coverage", "high_pct", "medium_pct")}) if cal else TrustConfig()
    band_pct = peak_band_pct(peak_spread_pct, cal["floor_pct"] if cal else 0.0, tcfg.z) if n_mem > 1 else float("nan")
    grade_ = "n/a (single model)" if n_mem == 1 else grade(band_pct, warnings, tcfg)
    report = {"mesh": str(mesh_path), "model": str(model_path), "model_type": cfg["model"], "trained_on": cfg["pack"],
              "nodes": len(pts), "load_N": load_N, "thickness_mm": t_mm, "inference_s": infer_s,
              "predicted_peak_S1_MPa": float(s1.max()), "training_ranges": rng, "warnings": warnings,
              "mesh_status": status, "ensemble_members": n_mem,
              "peak_spread_pct": peak_spread_pct, "peak_95_band_MPa": float(1.96 * peak_members.std()) if n_mem > 1 else None,
              "trust_grade": grade_, "peak_band_pct": band_pct,
              "trust_calibration": cal["path"] if cal else None}
    if truth is not None:
        truth = np.asarray(truth, float)
        err = s1 - truth
        fields.update({"S1 FEA [MPa]": truth, "Error pred-FEA [MPa]": err, "Abs error [MPa]": np.abs(err)})
        cm = case_metrics(s1, truth, float(s1.max()), float(truth.max()))
        report.update({"fea_peak_S1_MPa": float(truth.max()), "field_R2": cm["r2"], "MAE_MPa": cm["mae"],
                       "RMSE_MPa": cm["rmse"], "peak_error_pct": 100 * (s1.max() - truth.max()) / truth.max(),
                       "peak_accuracy": cm["acc_peak"]})
    write_fem(out_dir / "model.fem", pts, tris, t_mm, title=name)
    write_hwascii(out_dir / "results.hwascii", fields, title=f"{cfg['model']} prediction ({name})")
    write_vtu(out_dir / "prediction.vtu", pts, tris, fields)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    lines = [f"# Prediction report: {name}", "", f"- model: {cfg['model']} trained on {cfg['pack']} (`{model_path}`)",
             f"- mesh: `{mesh_path}` ({len(pts):,} nodes), load {load_N:g} N, thickness {t_mm:g} mm",
             f"- predicted peak S1: **{s1.max():.2f} MPa** (inference {infer_s:.2f} s)",
             f"- mesh status: **{status}**",
             (f"- ensemble of {n_mem}: peak {s1[i_pk]:.1f} ± {1.96 * peak_members.std():.1f} MPa (95 %), "
              f"spread {peak_spread_pct:.1f} %, peak band ±{band_pct:.1f} % -> trust **{grade_}**"
              + ("" if cal else " (uncalibrated: spread only)") if n_mem > 1 else "- single model (no uncertainty)")]
    if truth is not None:
        lines += [f"- FEA peak S1: {truth.max():.2f} MPa -> peak error **{report['peak_error_pct']:+.2f} %**",
                  f"- field R²: **{report['field_R2']:.4f}**, MAE {report['MAE_MPa']:.2f} MPa, RMSE {report['RMSE_MPa']:.2f} MPa"]
    lines += ["", "## Input-range checks", *(f"- WARNING: {w}" for w in warnings), *([] if warnings else ["- all inputs inside the training range"]),
              "", "## View in HyperView", "1. File > Open > Model: `model.fem`; Results: `results.hwascii`, then Apply.",
              "2. Contour > choose 'S1 predicted [MPa]' (or 'Abs error [MPa]') > Apply."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nfiles in {out_dir}")
    return {"case": name, **report}




if __name__ == "__main__":
    main()

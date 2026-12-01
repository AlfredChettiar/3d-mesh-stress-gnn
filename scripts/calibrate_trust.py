"""Fit the trust-grade floor on validation residuals, and re-grade an existing summary with it.

  python -m scripts.calibrate_trust fit   <validation summary.json from predict.py --val ...>
  python -m scripts.calibrate_trust apply <blind summary.json> [--calibration results/calibration/<ens>/trust_calibration.json]

fit  writes results/calibration/<ensemble>/trust_calibration.json (predict.py picks it up automatically).
apply writes summary_calibrated.json + calibrated.md next to the summary: the grade only depends on the
     ensemble spread, the warnings and the floor, so no model has to be re-run. It also reports how many
     blind cases fall inside their band (an out-of-sample check of the calibration). Units: percent of peak.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.nn.data import SPLITS
from src.trust import (
    TrustConfig,
    calibration_record,
    check_roles,
    ensemble_stamp,
    fit_floor,
    grade,
    peak_band_pct,
)

# leak warnings are expected on validation cases; only input-range warnings force LOW when re-grading
LEAK = "was in the model's"


def _rows(path: Path) -> tuple[list[dict], str]:
    rows = json.loads(path.read_text())
    if not rows or any(r.get("ensemble_members", 1) < 2 or "peak_error_pct" not in r for r in rows):
        raise SystemExit(f"{path}: need ensemble predictions (>= 2 members) on cases with FEA results")
    stamps = {ensemble_stamp(r["model"]) for r in rows}
    if len(stamps) != 1:
        raise SystemExit(f"{path}: rows from several ensembles: {sorted(stamps)}")
    return rows, stamps.pop()


def fit(summary: Path, cfg: TrustConfig) -> Path:
    rows, stamp = _rows(summary)
    cases = json.loads(SPLITS.read_text())["cases"]
    check_roles([r["case"] for r in rows], cases, "val")
    geo = {n: v["geometry"] for d in cases.values() for n, v in d.items()}
    errs = [r["peak_error_pct"] for r in rows]
    spreads = [r["peak_spread_pct"] for r in rows]
    floor = fit_floor(errs, spreads, cfg)
    inside = sum(abs(e) <= peak_band_pct(s, floor, cfg.z) + 1e-9 for e, s in zip(errs, spreads))
    rec = calibration_record(floor, stamp, len(rows), len({geo[r["case"]] for r in rows}), inside / len(rows),
                             summary.as_posix(), cfg)
    out = Path(f"results/calibration/{stamp}/trust_calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"floor {floor:.2f} % from {len(rows)} validation cases ({rec['n_val_meshes']} meshes); "
          f"{inside}/{len(rows)} inside the band -> {out}")
    return out


def apply(summary: Path, cal_path: Path | None) -> Path:
    rows, stamp = _rows(summary)
    cal_path = cal_path or Path(f"results/calibration/{stamp}/trust_calibration.json")
    cal = json.loads(cal_path.read_text())
    if cal["ensemble"] != stamp:
        raise SystemExit(f"{cal_path} was fitted for ensemble {cal['ensemble']}, not {stamp}")
    cfg = TrustConfig(**{k: cal[k] for k in ("z", "coverage", "high_pct", "medium_pct")})
    out_rows, lines = [], [f"# Calibrated trust grades: `{summary.as_posix()}`", "",
                           (f"Floor {cal['floor_pct']:.2f} % fitted on {cal['n_val_cases']} validation cases "
                            f"(`{cal_path.as_posix()}`); band = sqrt(floor² + ({cfg.z}·spread)²); HIGH <= "
                            f"{cfg.high_pct:g} %, MEDIUM <= {cfg.medium_pct:g} %."), "",
                           "| case | peak error % | spread % | band ± % | inside | old grade | new grade |",
                           "|---|---|---|---|---|---|---|"]
    inside = 0
    for r in rows:
        band = peak_band_pct(r["peak_spread_pct"], cal["floor_pct"], cfg.z)
        new = grade(band, [w for w in r["warnings"] if LEAK not in w], cfg)
        ok = abs(r["peak_error_pct"]) <= band
        inside += ok
        out_rows.append({**r, "trust_grade_uncalibrated": r["trust_grade"], "trust_grade": new,
                         "peak_band_pct": band, "trust_calibration": cal_path.as_posix()})
        lines.append(f"| {r['case']} | {r['peak_error_pct']:+.2f} | {r['peak_spread_pct']:.2f} | {band:.2f} | "
                     f"{'yes' if ok else 'NO'} | {r['trust_grade']} | {new} |")
    count = {g: sum(r["trust_grade"] == g for r in out_rows) for g in ("HIGH", "MEDIUM", "LOW")}
    lines += ["", f"**{inside}/{len(rows)} cases inside their band (target {cfg.coverage:.0%}). Grades: "
              + ", ".join(f"{k} {v}" for k, v in count.items()) + ".**"]
    (summary.parent / "summary_calibrated.json").write_text(json.dumps(out_rows, indent=2) + "\n")
    out = summary.parent / "calibrated.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["fit", "apply"])
    ap.add_argument("summary", type=Path)
    ap.add_argument("--calibration", type=Path, help="apply: trust_calibration.json (default: by ensemble ID)")
    ap.add_argument("--coverage", type=float, default=TrustConfig.coverage, help="fit: target coverage")
    a = ap.parse_args()
    if a.action == "fit":
        fit(a.summary, TrustConfig(coverage=a.coverage))
    else:
        apply(a.summary, a.calibration)


if __name__ == "__main__":
    main()

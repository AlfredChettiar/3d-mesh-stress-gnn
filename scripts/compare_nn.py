"""Summarise all runs into runs/summary.md and runs/summary.json (validation on held-out training cases)."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    rows = []
    for m in sorted(Path("runs").glob("*/*/*/metrics.json")):
        if "smoke" in m.parts[-3]:
            continue
        r = json.loads(m.read_text())
        v = r["val"]
        rows.append({"pack": m.parts[-4], "model": m.parts[-3], "run": m.parts[-2], "code_version": r.get("code_version", "-"), "overall": v["overall"],
                     "global": v["global"], "field": v["field"], "mae_MPa": v["mae"], "ae_in_peak_MPa": v["ae_in_peak"],
                     "worst_r2": v["worst_r2"], "params": r["n_params"], "best_epoch": r["best_epoch"],
                     "train_min": r["train_time_s"] / 60, "infer_s": r["inference_time_s_per_case"],
                     "n_val": len(r["val_cases"])})
    Path("runs/summary.json").write_text(json.dumps(rows, indent=2))
    lines = ["| pack | model | run | overall | global | field | MAE MPa | AE peak MPa | worst R² | params | train min | infer s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['pack']} | {r['model']} | {r['run']} | {r['overall']:.4f} | {r['global']:.4f} | {r['field']:.4f} | "
                     f"{r['mae_MPa']:.2f} | {r['ae_in_peak_MPa']:.2f} | {r['worst_r2']:.4f} | {r['params']:,} | "
                     f"{r['train_min']:.1f} | {r['infer_s']:.2f} |")
    Path("runs/summary.md").write_text("Validation on held-out training cases (not the AIPhysics hidden holdout).\n\n"
                                       + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

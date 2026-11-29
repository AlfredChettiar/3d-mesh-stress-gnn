"""Build the BYOM archive for one pack and run the offline contract check.

Usage: python -m scripts.package_submission --dataset d1 [--name PA-PODGP-d1]
Output: submissions/nafems-<dataset>.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

RUNTIME = ["geometry.py", "physics.py", "gp.py", "model.py"]
KTN_PACKS = {"d1", "d2", "d3", "d4"}
SUMMARY = ("Physics-anchored reduced-order model: every mesh is mapped to a fixed hole-edge-to-plate-edge "
           "reference domain, S1 is normalised by net-section nominal stress (so load and thickness scale "
           "out exactly), compressed with POD and regressed with ARD Gaussian processes on dimensionless "
           "geometry. Peak/Kt is a GP residual on Heywood's formula with a hole-edge mesh-density input "
           "that corrects FEA discretisation bias. Numpy-only, trains in seconds on CPU, calibrated "
           "uncertainty. Weaker if geometry leaves the training envelope.")


def build(dataset: str, name: str) -> Path:
    res = Path("results") / dataset
    metrics = json.loads((res / "metrics.json").read_text())
    stage = Path("submissions") / f"nafems-{dataset}"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "plugin" / "pwh_rt").mkdir(parents=True)
    (stage / "plugin" / "model").mkdir()
    for f in RUNTIME:
        src = Path("src", f).read_text()
        (stage / "plugin" / "pwh_rt" / f).write_text(re.sub(r"\bfrom src\.", "from .", src))
    (stage / "plugin" / "pwh_rt" / "__init__.py").write_text("")
    glob = ["peak_S1_MPa", "Ktn_measured"] if dataset in KTN_PACKS else ["peak_S1_MPa"]
    tpl = Path("plugin_template/__init__.py").read_text().replace("__GLOBAL_OUTPUTS__", repr(glob))
    (stage / "plugin" / "__init__.py").write_text(tpl)
    shutil.copy(res / "model.npz", stage / "plugin" / "model" / "model.npz")
    (stage / "requirements.txt").write_text("numpy\n")
    sub = {"schemaVersion": 1, "benchmarkId": f"nafems-{dataset}", "modelType": "byom",
           "pluginDir": "plugin", "displayName": name, "architecture": "POD-GP",
           "architectureSummary": SUMMARY,
           "trainingTimeSeconds": round(metrics["train_time_s"] + metrics["prep_time_s"], 1),
           "trainingHardwareSummary": "1 node · 2 vCPU · no GPU",
           "trainingHardwareDetails": "3 GB RAM · Linux VM on an HP OmniBook 5 laptop (AMD Ryzen AI) · numpy only",
           "hyperparameters": {"features": list(metrics["features"]), "pod_modes": metrics["n_modes"],
                               "reference_grid": "96 x 360 (sqrt(s), theta)", "kernel": "ARD RBF + white",
                               "gp_restarts": 4, "gp_adam_iters": 300, "variant": metrics["chosen_variant"],
                               "mesh_feature": "log(#hole-edge nodes) in Kt head"}}
    (stage / "submission.json").write_text(json.dumps(sub, indent=2))
    out = Path("submissions") / f"nafems-{dataset}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(stage).as_posix())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--name")
    a = ap.parse_args()
    out = build(a.dataset, a.name or f"PA-PODGP-{a.dataset}")
    rc = subprocess.call([sys.executable, "-m", "tests.contract_check", str(out), "--dataset", a.dataset])
    print(f"archive={out} size={out.stat().st_size / 1e6:.2f} MB "
          f"sha256={hashlib.sha256(out.read_bytes()).hexdigest()} contract_check={'PASS' if rc == 0 else 'FAIL'}")
    sys.exit(rc)


if __name__ == "__main__":
    main()

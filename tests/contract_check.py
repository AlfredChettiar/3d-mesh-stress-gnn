"""Offline check of a BYOM archive against the AIPhysics contract before any upload.

Usage: python -m tests.contract_check submissions/nafems-d1.zip --dataset d1
Runs the plugin in an isolated `python -I` subprocess with only numpy + the mock contract,
with scipy/sklearn/torch imports blocked.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ALLOWED = ("submission.json", "requirements.txt", "plugin/__init__.py", "plugin/model/model.npz",
           "plugin/pwh_rt/__init__.py", "plugin/pwh_rt/geometry.py", "plugin/pwh_rt/physics.py",
           "plugin/pwh_rt/gp.py", "plugin/pwh_rt/model.py")
PARAMS = {"d_mm", "t_mm", "L_mm", "W_mm", "offset_w_mm", "offset_z_mm", "F_N"}
KTN_PACKS = {"d1", "d2", "d3", "d4"}

DRIVER = r'''
import importlib, inspect, json, sys
import numpy as np
for m in ("scipy", "sklearn", "torch", "pandas"):
    sys.modules[m] = None
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from aiphysics_eval.byom_contract import AIPhysicsModel
plugin = importlib.import_module("plugin")
classes = [c for c in vars(plugin).values() if inspect.isclass(c) and issubclass(c, AIPhysicsModel) and c is not AIPhysicsModel]
assert len(classes) == 1, f"expected exactly one AIPhysicsModel subclass, got {classes}"
from pathlib import Path
model = classes[0](Path(sys.argv[2]) / "plugin")
params = [p.name for p in model.describe_parameters()]
outs = model.describe_outputs()

class Mesh:
    def __init__(self, pts): self.points, self.point_data = pts.astype(np.float32), {}
    @property
    def n_points(self): return len(self.points)
    def __setitem__(self, k, v): self.point_data[k] = v
    def __getitem__(self, k): return self.point_data[k]

z = np.load(sys.argv[3])
res = {}
for tag, pts in (("case", z["points"]), ("shuffled", z["points"][z["perm"]]),
                 ("subset", z["points"][z["perm"][: len(z["perm"]) * 2 // 3]])):
    mesh = Mesh(pts)
    r = model.run_inference(mesh, json.loads(str(z["params"])))
    a = r.mesh["S_Principal_Max_pred"]
    res[tag] = {"dtype": str(a.dtype), "n": int(len(a)), "n_points": mesh.n_points,
                "finite": bool(np.isfinite(a).all()), "globals": r.global_outputs}
    np.save(Path(sys.argv[4]) / f"{tag}.npy", a)
print(json.dumps({"params": params, "point_fields": outs.point_fields,
                  "global_outputs": outs.global_outputs, "runs": res}))
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    errors: list[str] = []
    arc = Path(a.archive)
    if arc.stat().st_size > 20e6:
        errors.append(f"archive too large: {arc.stat().st_size / 1e6:.1f} MB")
    with zipfile.ZipFile(arc) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        extra = sorted(set(names) - set(ALLOWED))
        missing = sorted(set(ALLOWED) - set(names))
        if extra or missing:
            errors.append(f"layout: extra={extra} missing={missing}")
        sub = json.loads(zf.read("submission.json"))
        tmp = Path(tempfile.mkdtemp())
        zf.extractall(tmp / "arc")
    for k in ("schemaVersion", "modelType", "pluginDir", "architecture"):
        if k not in sub:
            errors.append(f"submission.json missing {k}")
    if sub.get("benchmarkId") != f"nafems-{a.dataset}" or sub.get("modelType") != "byom" or sub.get("pluginDir") != "plugin":
        errors.append(f"submission.json ids wrong: {sub.get('benchmarkId')}, {sub.get('modelType')}, {sub.get('pluginDir')}")
    if (tmp / "arc" / "requirements.txt").read_text().split() != ["numpy"]:
        errors.append("requirements.txt must contain only numpy")

    from src.dataset import load_pack
    from src.metrics import case_metrics
    case = load_pack("", cache=f"data/{a.dataset}/cache.npz")[0]
    perm = np.random.default_rng(0).permutation(len(case.points))
    np.savez(tmp / "case.npz", points=case.points, perm=perm, params=json.dumps(case.params))
    (tmp / "out").mkdir()
    (tmp / "driver.py").write_text(DRIVER)
    p = subprocess.run([sys.executable, "-I", str(tmp / "driver.py"), str(Path("tests/fake_contract").resolve()),
                        str(tmp / "arc"), str(tmp / "case.npz"), str(tmp / "out")], capture_output=True, text=True)
    if p.returncode != 0:
        errors.append(f"plugin crashed:\n{p.stderr[-2000:]}")
    else:
        r = json.loads(p.stdout.strip().splitlines()[-1])
        want_g = ["peak_S1_MPa", "Ktn_measured"] if a.dataset in KTN_PACKS else ["peak_S1_MPa"]
        if set(r["params"]) != PARAMS:
            errors.append(f"parameter names {r['params']}")
        if r["point_fields"] != ["S_Principal_Max"] or r["global_outputs"] != want_g:
            errors.append(f"outputs {r['point_fields']} {r['global_outputs']} (want {want_g})")
        for tag, run in r["runs"].items():
            if run["dtype"] != "float64" or run["n"] != run["n_points"] or not run["finite"]:
                errors.append(f"{tag}: bad nodal output {run}")
            if sorted(run["globals"]) != sorted(want_g) or not all(np.isfinite(list(run["globals"].values()))):
                errors.append(f"{tag}: bad globals {run['globals']}")
        full = np.load(tmp / "out" / "case.npy")
        shuf = np.load(tmp / "out" / "shuffled.npy")
        if not np.allclose(full[perm], shuf, rtol=1e-6, atol=1e-6):
            errors.append("prediction depends on point order")
        g = r["runs"]["case"]["globals"]
        m = case_metrics(full, case.s1, g["peak_S1_MPa"], case.peak, g.get("Ktn_measured"), case.ktn)
        print(f"sanity on training case {case.name}: R2={m['r2']:.5f} acc_peak={m['acc_peak']:.5f} acc_ktn={m['acc_ktn']}")
        if m["r2"] < 0.99:
            errors.append(f"sanity R2 too low: {m['r2']}")
    for e in errors:
        print("ERROR:", e)
    print("CONTRACT CHECK", "FAIL" if errors else "PASS")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())

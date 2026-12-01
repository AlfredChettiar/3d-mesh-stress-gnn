"""Build the Colab launcher notebook and the versioned code bundle.

Usage: python -m scripts.make_colab_notebook
Outputs:
  notebooks/train_colab.ipynb  fixed launcher (upload to Drive once; it never needs to change)
  dist/code_bundle.tar.xz      code + VERSION (git commit); replace it on Drive whenever the code changes
The launcher reads MyDrive/3d-mesh-stress-gnn/code_bundle.tar.xz, prints its VERSION, downloads the public
NAFEMS packs (or reuses cached features on Drive), runs tests + smoke runs, then trains the models listed in the
settings cell. Every run gets its own folder runs/<pack>/<model>/<date-time>_<version>_seed<k> on Drive.
"""
from __future__ import annotations

import io
import json
import subprocess
import tarfile
import time
from pathlib import Path

INCLUDE = ["src/__init__.py", "src/io_vtu.py", "src/dataset.py", "src/physics.py", "src/metrics.py", "src/meshdata.py",
           "src/nn/*.py", "src/export_hw.py", "src/trust.py", "data/splits.json", "predict.py", "scripts/__init__.py", "scripts/compare_nn.py", "scripts/calibrate_trust.py", "scripts/watch_training.py",
           "tests/__init__.py", "tests/run.py", "tests/conftest.py", "tests/test_io_vtu.py", "tests/test_physics.py",
           "tests/test_metrics.py", "tests/test_meshdata.py", "tests/test_nn.py", "tests/test_trust.py"]
S3 = "https://aiphysics-public-datasets-prod.s3.us-east-2.amazonaws.com/plate-with-hole"


def version() -> str:
    h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "src", "scripts", "tests"], capture_output=True, text=True).stdout.strip()
    return (h or "unknown") + ("-dirty" if dirty else "")


def build_bundle(path: Path) -> str:
    v = version()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:xz") as t:
        for pat in INCLUDE:
            for p in sorted(Path(".").glob(pat)):
                if "__pycache__" not in p.parts:
                    t.add(p, p.as_posix())
        data = f"{v} built {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode()
        info = tarfile.TarInfo("VERSION")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    return v


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def launcher() -> dict:
    cells = [
        md("""
# Mesh stress surrogate training (Colab launcher)
This notebook never changes. The code comes from `MyDrive/3d-mesh-stress-gnn/code_bundle.tar.xz` (its git version is
printed below and recorded in every run). Each run is saved to its own folder
`runs/<pack>/<model>/<date-time>_<version>_seed<k>` on Drive, so nothing is overwritten.

**Before running:** Runtime → Change runtime type → **T4 GPU**. Edit the settings cell if needed, then Runtime → Run all.
Validation is on held-out *training* cases, not the AIPhysics hidden holdout.
"""),
        code("""
# Settings
MODELS = ["transolver", "mgn"]   # models to train, in order
PACK = "all"                      # "all" = one joint model on D1-D6; or "d1" ... "d6"
MINUTES = 90                      # wall-clock budget per model
"""),
        code("""
# 1. GPU check
import torch, subprocess
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU, then Run all again"
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
"""),
        code("""
# 2. Google Drive (a consent pop-up appears once) and the code bundle
from google.colab import drive
drive.mount("/content/drive")
import os, shutil, tarfile
DRIVE = "/content/drive/MyDrive/3d-mesh-stress-gnn"
os.makedirs(f"{DRIVE}/runs", exist_ok=True); os.makedirs(f"{DRIVE}/data", exist_ok=True)
shutil.rmtree("/content/work", ignore_errors=True); os.makedirs("/content/work")
tarfile.open(f"{DRIVE}/code_bundle.tar.xz", "r:xz").extractall("/content/work")
os.chdir("/content/work")
os.symlink(f"{DRIVE}/runs", "runs")          # logs + checkpoints land on Drive immediately
print("code version:", open("VERSION").read())
"""),
        code(f"""
# 3. Training data: reuse feature caches from Drive, else download the public packs and build them (~5 min)
for i in range(1, 7):
    d = f"d{{i}}"
    os.makedirs(f"data/{{d}}", exist_ok=True)
    cached = f"{{DRIVE}}/data/{{d}}_nn_cache.npz"
    if os.path.exists(cached):
        shutil.copy(cached, f"data/{{d}}/nn_cache.npz"); print(d, "cache from Drive"); continue
    os.makedirs("train", exist_ok=True)
    subprocess.run(f"curl -sSfL {S3}/nafems-{{d}}-train-v1.tar.gz | tar xz -C train "
                   "--exclude='*.stl' --exclude='*.vtp' --exclude='*.webp' --exclude='*/case_data/*' --exclude='*.vtm'",
                   shell=True, check=True)
    subprocess.run(["python", "-c", f"from src.nn.data import load_samples; s=load_samples('{{d}}'); print('{{d}}', len(s), 'cases')"], check=True)
    shutil.copy(f"data/{{d}}/nn_cache.npz", cached)
"""),
        code("""
# 4. Live monitor helper: training runs in the background, dashboard redrawn every 30 s (also saved to Drive: runs/live.png)
import sys, time
import matplotlib.pyplot as plt
from IPython.display import clear_output, display
sys.path.insert(0, "/content/work")
from scripts import watch_training as W

def run_with_monitor(cmd, every=30):
    log = open("/content/last_run.log", "w")
    p = subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, cwd="/content/work")
    fig = plt.figure(figsize=(12, 7.5))
    while p.poll() is None:
        time.sleep(every)
        try:
            W.draw(fig, plt); clear_output(wait=True); display(fig)
        except Exception as e:
            print("monitor:", e)
    W.draw(fig, plt); clear_output(wait=True); display(fig); plt.close(fig)
    print(open("/content/last_run.log").read()[-2000:])
    if p.returncode:
        raise RuntimeError(f"training exited with code {p.returncode} (see /content/last_run.log)")
"""),
        code("""
# 5. Tests + 1-minute smoke runs on the GPU (catch problems before the long runs)
!python -m tests.run | tail -3
for m in MODELS:
    !python -m src.nn.train --pack d1 --model {m} --smoke --out-root /content/smoke | tail -1
"""),
        code("""
# 6. Training
for m in MODELS:
    run_with_monitor(f"python -m src.nn.train --pack {PACK} --model {m} --epochs 5000 --max-minutes {MINUTES}")
"""),
        code("""
# 7. Summary of every run on Drive (also saved as runs/summary.md)
!python -m scripts.compare_nn
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    v = build_bundle(Path("dist/code_bundle.tar.xz"))
    nb = Path("notebooks/train_colab.ipynb")
    nb.write_text(json.dumps(launcher(), indent=1))
    print(f"bundle version {v}: dist/code_bundle.tar.xz ({Path('dist/code_bundle.tar.xz').stat().st_size / 1e3:.0f} kB); "
          f"launcher {nb} ({nb.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()

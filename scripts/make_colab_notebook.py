"""Build notebooks/train_colab.ipynb: a self-contained Colab notebook with the code embedded.

Usage: python -m scripts.make_colab_notebook [--minutes 90]
The notebook downloads the public NAFEMS packs from S3, builds feature caches, runs the tests and a smoke run,
then trains Transolver and MeshGraphNet jointly on all six packs on the GPU. Logs and checkpoints go to
Google Drive (MyDrive/3d-mesh-stress-gnn) after every evaluation, so a disconnect loses little.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

INCLUDE = ["src/__init__.py", "src/io_vtu.py", "src/dataset.py", "src/physics.py", "src/metrics.py", "src/meshdata.py",
           "src/nn/*.py", "scripts/__init__.py", "scripts/compare_nn.py", "scripts/watch_training.py", "tests/__init__.py", "tests/run.py",
           "tests/conftest.py", "tests/test_io_vtu.py", "tests/test_physics.py", "tests/test_metrics.py",
           "tests/test_meshdata.py", "tests/test_nn.py"]
S3 = "https://aiphysics-public-datasets-prod.s3.us-east-2.amazonaws.com/plate-with-hole"


def code_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as t:
        for pat in INCLUDE:
            for p in sorted(Path(".").glob(pat)):
                if "__pycache__" not in p.parts:
                    t.add(p, p.as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def build(minutes: int, models: list[str]) -> dict:
    cells = [
        md("""
# Mesh stress surrogate: Transolver vs MeshGraphNet on GPU
Trains both general mesh models **jointly on all six NAFEMS plate-with-hole packs** with the same time budget,
validates each pack on its own held-out cases, and saves logs + best checkpoints to Google Drive
(`MyDrive/3d-mesh-stress-gnn/runs`) after every evaluation.

**Before running:** Runtime → Change runtime type → **T4 GPU**. Then Runtime → Run all.
Validation is on held-out *training* cases, not the AIPhysics hidden holdout.
"""),
        code("""
# 1. GPU check
import torch, subprocess
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU, then Run all again"
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
"""),
        code("""
# 2. Google Drive for results (a consent pop-up appears once)
from google.colab import drive
drive.mount("/content/drive")
import os
DRIVE = "/content/drive/MyDrive/3d-mesh-stress-gnn"
os.makedirs(f"{DRIVE}/runs", exist_ok=True); os.makedirs(f"{DRIVE}/data", exist_ok=True)
"""),
        code(f"""
# 3. Unpack the project code (embedded in this notebook)
import base64, io, tarfile, os
CODE_B64 = "{code_b64()}"
os.makedirs("/content/work", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_B64)), mode="r:xz").extractall("/content/work")
os.chdir("/content/work")
if not os.path.exists("runs"):
    os.symlink(f"{{DRIVE}}/runs", "runs")      # logs + checkpoints land on Drive immediately
print(sorted(os.listdir(".")))
"""),
        code(f"""
# 4. Training data: reuse feature caches from Drive, else download the public packs and build them (~5 min)
%cd /content/work
import os, shutil, subprocess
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
# Live monitor helper: runs training in the background and redraws the dashboard every 30 s
import subprocess, sys, time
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
            W.draw(fig, plt); clear_output(wait=True); display(fig)   # also saved to Drive: runs/live.png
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
!python -m src.nn.train --pack d1 --model transolver --smoke --out-root /content/smoke | tail -2
!python -m src.nn.train --pack d1 --model mgn --smoke --out-root /content/smoke | tail -2
"""),
        code(f"""
# 6. Joint model on all six packs: Transolver ({minutes} min budget)
MODELS = {models!r}     # edit to re-run only one model, e.g. ["transolver"]
if "transolver" in MODELS:
    run_with_monitor("python -m src.nn.train --pack all --model transolver --epochs 5000 --max-minutes {minutes}")
"""),
        code(f"""
# 7. Joint model on all six packs: MeshGraphNet ({minutes} min budget)
if "mgn" in MODELS:
    run_with_monitor("python -m src.nn.train --pack all --model mgn --epochs 5000 --max-minutes {minutes}")
"""),
        code("""
# 8. Summary (also saved to Drive as runs/summary.md)
!python -m scripts.compare_nn
import json
for m in ("transolver", "mgn"):
    p = f"runs/all/{m}/seed0/metrics.json"
    if os.path.exists(p):
        r = json.load(open(p))
        print(m, {k: round(v["overall"], 4) for k, v in r["val"]["per_pack"].items()})
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=90)
    ap.add_argument("--models", nargs="+", default=["transolver", "mgn"])
    ap.add_argument("--out", default="notebooks/train_colab.ipynb")
    a = ap.parse_args()
    out = Path(a.out)
    out.write_text(json.dumps(build(a.minutes, a.models), separators=(",", ":")))
    print(out, f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()

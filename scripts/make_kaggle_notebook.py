"""Build notebooks/train_kaggle.ipynb: tuned Transolver 4-seed ensemble on Kaggle's 2x T4 + blind validation.

Usage: python -m scripts.make_kaggle_notebook   (run after scripts.make_colab_notebook has built dist/code_bundle.tar.xz)
Kaggle settings: Accelerator = GPU T4 x2, Internet = On. Then "Save Version" > "Save & Run All (Commit)":
the run continues with the browser closed; results appear under the version's Output tab (outputs.zip).
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

from scripts.make_colab_notebook import S3, code, md

SETTINGS = {"MINUTES": 60, "LR": 5e-4, "PATIENCE": 200, "SEEDS": [0, 1, 2, 3]}


def build() -> dict:
    b64 = base64.b64encode(Path("dist/code_bundle.tar.xz").read_bytes()).decode()
    cells = [
        md("""
# Transolver ensemble on Kaggle (2x T4) + blind validation
Settings: Accelerator **GPU T4 x2**, Internet **On**. Run with **Save Version → Save & Run All (Commit)** (keeps running
with the browser closed). Output: `outputs.zip` (runs + validation with HyperView files) in the version's Output tab.
"""),
        code(f"""
# Settings
MINUTES = {SETTINGS['MINUTES']}      # budget per seed
LR = {SETTINGS['LR']}            # halved vs. first run (that run oscillated and stopped early)
PATIENCE = {SETTINGS['PATIENCE']}      # epochs without validation improvement
SEEDS = {SETTINGS['SEEDS']}     # 2 run in parallel (one per T4)
"""),
        code(f"""
# 1. GPUs + code bundle (embedded; its git version is printed and recorded in every run)
import base64, io, os, subprocess, tarfile, time, glob, json
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
WORK, OUT = "/kaggle/temp/work", "/kaggle/working"
os.makedirs(WORK, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64}")), mode="r:xz").extractall(WORK)
os.chdir(WORK)
print("code version:", open("VERSION").read())
"""),
        code(f"""
# 2. Public NAFEMS data from S3 + feature caches (~5-10 min)
for i in range(1, 7):
    d = f"d{{i}}"
    if os.path.exists(f"data/{{d}}/nn_cache.npz"):
        continue
    os.makedirs("train", exist_ok=True)
    subprocess.run(f"curl -sSfL {S3}/nafems-{{d}}-train-v1.tar.gz | tar xz -C train "
                   "--exclude='*.stl' --exclude='*.vtp' --exclude='*.webp' --exclude='*/case_data/*' --exclude='*.vtm'",
                   shell=True, check=True)
    subprocess.run(["python", "-c", f"from src.nn.data import load_samples; print('{{d}}', len(load_samples('{{d}}')), 'cases')"], check=True)
"""),
        code("""
# 3. Tests + GPU smoke run
!python -m tests.run | tail -2
!python -m src.nn.train --pack d1 --model transolver --smoke --out-root /kaggle/temp/smoke | tail -1
"""),
        code("""
# 4. Train the ensemble: two seeds at a time, one per GPU; progress every 2 min
def train(seed, gpu):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    cmd = ["python", "-m", "src.nn.train", "--pack", "all", "--model", "transolver", "--seed", str(seed), "--epochs", "5000",
           "--max-minutes", str(MINUTES), "--lr", str(LR), "--patience", str(PATIENCE), "--out-root", f"{OUT}/runs"]
    return subprocess.Popen(cmd, env=env, stdout=open(f"{OUT}/train_seed{seed}.out", "w"), stderr=subprocess.STDOUT)

for k in range(0, len(SEEDS), 2):
    procs = {s: train(s, g) for g, s in enumerate(SEEDS[k:k + 2])}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(120)
        for s in procs:
            lines = [l for l in open(f"{OUT}/train_seed{s}.out") if l.startswith(("ep", "DONE", "early", "time"))]
            print(f"seed {s}: {lines[-1].strip() if lines else 'starting'}")
    print({s: p.returncode for s, p in procs.items()})
"""),
        code("""
# 5. Blind validation of the ensemble on all 30 unseen cases (HyperView files + summary)
models = sorted(glob.glob(f"{OUT}/runs/all/transolver/*/model.pt"))
print(len(models), "members"); [print(" ", m) for m in models]
TAG = os.path.basename(os.path.dirname(models[0]))
MODEL_ARGS = " ".join(models)
!python predict.py --blind d1,d2,d3,d4,d5,d6 --model {MODEL_ARGS} --out {OUT}/validation/all_transolver_ensemble_{TAG} | tail -45
"""),
        code("""
# 6. One zip to download (Output tab)
!cd /kaggle/working && zip -qr outputs.zip runs validation train_seed*.out && ls -la outputs.zip
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    out = Path("notebooks/train_kaggle.ipynb")
    out.write_text(json.dumps(build(), indent=1))
    print(out, f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()

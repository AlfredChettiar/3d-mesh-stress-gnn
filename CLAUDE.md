# CLAUDE.md

Guidance for Claude when working in this repository. `SPEC.md` holds the project specification.

## Project

Mesh-based ML surrogate that predicts the nodal **max principal stress (S1)** field of a tension-loaded plate
with a hole, trained on the public AIPhysics.org NAFEMS plate-with-hole datasets D1–D6 (178 cases, 140 unique
meshes, real FEA results). Selected model: a 4-seed **Transolver** ensemble. `predict.py` applies it to any
plate mesh and writes OptiStruct `.fem` + Altair `.hwascii` (HyperView), `.vtu`, a report, and a calibrated
trust grade (HIGH / MEDIUM / LOW).

## Hard rules

- **Never submit anything to the AIPhysics/NAFEMS leaderboard.** Compare only against published numbers.
  `plugin_template/`, `scripts/package_submission.py` and `docs/submission_contract.md` are history; do not use them.
- **Blind-test cases (role `test` in `data/splits.json`) are never used for training, checkpoint selection or
  calibration.** The split is grouped by geometry because D1, D2 and D4 share meshes; never re-split by case.
- **Traceability:** every reported number must come from a committed results file. Run IDs are
  `<YYYYmmdd-HHMMSS>_<gitversion>_seed<k>`; one fixed Colab launcher reads a versioned code bundle. Don't create
  a new notebook per run.
- Develop on a feature branch and open a PR (Alfred merges from the GitHub app). Don't push to `main`.

## Units and physics

- Units are **mm, N, MPa** throughout, as in the NAFEMS data. No SI conversion.
- Targets are normalized for training; all metrics are reported in MPa after de-normalizing.
- Stress fields must be finite. Peak error is signed: (predicted peak − FEA peak) / FEA peak, in percent.
- Ground truth is the datasets' FEA. The closed-form relations in `src/physics.py` only non-dimensionalize.

## Layout

```
predict.py              standalone predictor (HyperView/ParaView files, report, trust grade); not used in training
src/
  dataset.py io_vtu.py  NAFEMS case reader; numpy-only VTK XML reader/writer
  meshdata.py           solver-independent mesh sample + general node/edge features
  metrics.py            AIPhysics-style scoring (field R², peak accuracy, Ktn)
  trust.py              calibrated peak band + trust grade (floor fitted on validation cases)
  export_hw.py          .fem + .hwascii writers
  physics.py geometry.py gp.py model.py   POD-GP baseline (per pack)
  nn/data.py            feature caches, geometry-grouped split (data/splits.json), case lists by role
  nn/models.py          Transolver and MeshGraphNet in plain PyTorch
  nn/train.py           training + validation; writes runs/<pack>/<model>/<run_id>/{model.pt,metrics.json,...}
scripts/                calibrate_trust, render_contours, portfolio_error_strip, make_*_notebook, compare_nn, ...
results/                committed results: validation/<run>/summary.json, calibration/<ensemble>/, figures/, d1..d5 (POD-GP)
docs/                   results_blind_comparison.md (main results write-up)
notebooks/              train_colab.ipynb (fixed launcher), train_kaggle.ipynb (generated, embeds the bundle)
train/ data/ runs/ validation/ dist/   local data, caches, checkpoints and outputs (git-ignored)
```

## Commands

```bash
python -m src.nn.train --pack all --model transolver --seed 0 --max-minutes 60    # one ensemble member
python predict.py --blind d1,d2,d3,d4,d5,d6 --model <m0> <m1> <m2> <m3> --out validation/<name>
python predict.py --val d1,d2,d3,d4,d5,d6 --model <...> --calibration none --out validation/<name>
python -m scripts.calibrate_trust fit results/validation/<val run>/summary.json
python -m scripts.calibrate_trust apply results/validation/<blind run>/summary.json
python -m scripts.render_contours <validation dir> <case> ... --tag <tag>
python -m scripts.make_colab_notebook && python -m scripts.make_kaggle_notebook   # bundle + notebooks
pytest -q            # or: python -m tests.run (no pytest needed; used on Kaggle)
```

On the Windows laptop, use `.venv\Scripts\python.exe` (set up by `setup_windows.bat`, CPU PyTorch).

## Compute

Free Colab T4, and Kaggle T4 x2 via "Save & Run All (Commit)". The laptop (Ryzen 5, 16 GB, CPU only) is for
inference and small runs, only when it's on. The Kaggle notebook's `PRETRAINED` setting reuses earlier
checkpoints without retraining.

## Code style and tests

- `ruff` with line length 100. Type hints and short docstrings that state units on public functions.
- Vectorized NumPy/torch over Python loops over nodes. Seed all randomness.
- Tests live in `tests/` (one module per `src/` module where practical). Keep them CPU-only and fast; tests
  that need torch or local data skip cleanly. Run them before every commit.
- When adding a `src/`, `scripts/` or `tests/` file that runs on Colab or Kaggle, add it to `INCLUDE` in
  `scripts/make_colab_notebook.py`.
- Don't commit data, checkpoints, `.venv/`, `runs/`, `validation/` or `dist/`.

# SPEC: mesh-based stress-field surrogate for a plate with a hole

## 1. Goal

Predict the nodal max principal stress field S1 [MPa] of a tension-loaded plate with a hole directly from its
FEA mesh, in seconds and without a solver run. The surrogate must work on meshes it has never seen (any node
count and topology) and tell the engineer how far to trust each prediction. This is a portfolio study of
AI-assisted CAE: honest blind testing, traceable numbers, HyperView-ready outputs.

## 2. Data

- Public AIPhysics.org NAFEMS plate-with-hole training packs **D1–D6**: 178 cases on 140 unique shell meshes,
  each with FEA S1 results. Read from `.vtu` + `case_data.yml` (`src/dataset.py`, `src/io_vtu.py`).
- Units: mm, N, MPa.
- Each pack varies a different subset of the plate parameters (hole size, plate proportions, hole position,
  thickness, load); D6 varies all seven together.

## 3. Split (`data/splits.json`, `src/nn/data.py`)

- Grouped by **geometry**, because D1, D2 and D4 share meshes and differ only in load or thickness. Cases that
  share a mesh always get the same role.
- Roles: `train`, `val` (15 % of geometries; checkpoint selection and trust calibration) and `test`
  (15 %; **blind**, used only for the final report). Val and test groups come from the interior of each pack's
  parameter envelope. Seed 0.
- Blind test: 30 cases on 21 unique meshes. Validation: 24 cases on 21 meshes.

## 4. Features and models

- `src/meshdata.py`: solver-independent features, 11 per node (scaled coordinates, distance to the boundary,
  boundary and support flags, load direction, thickness, element-type flag) plus edge features. The target is
  stress divided by the nominal stress `sigma_ref`, so one model covers all load levels.
- `src/nn/models.py` (plain PyTorch):
  - **Transolver**: physics-attention over learned slices of the mesh. Selected model.
  - **MeshGraphNet**: message passing on mesh edges. Compared and rejected (fails on coarse D3 meshes).
- Baseline: per-pack **POD-GP** on a reference domain (`src/model.py`, `src/gp.py`, `src/geometry.py`;
  results in `results/d1`–`d5`).

## 5. Training (`src/nn/train.py`)

- One joint model on all packs (`--pack all`), with a wall-clock budget, early stopping on the validation set,
  and the best checkpoint restored.
- Each run writes `runs/<pack>/<model>/<run_id>/` with `model.pt`, `metrics.json` (config, split, per-case val
  metrics, code version) and the training history.
- Ensemble: 4 seeds of the tuned Transolver (lr 5e-4, patience 200, 60 min per seed) on Kaggle T4 x2, code
  version `9ddb83b`.

## 6. Predictor (`predict.py`)

- Input: a NAFEMS case folder, or any `.vtu`/`.vtp` shell mesh plus load [N] and thickness [mm].
- Output per case: `model.fem` + `results.hwascii` (HyperView), `prediction.vtu` (ParaView), `report.md/json`.
- With an ensemble: mean field, member spread, and a **95 % band on the peak error**:
  `band = sqrt(floor² + (1.96 · spread)²)`. `floor` is fitted split-conformally on the validation cases
  (`scripts/calibrate_trust.py`; it refuses blind cases) and stored per ensemble in
  `results/calibration/<ensemble>/trust_calibration.json`.
- Trust grade: HIGH if band ≤ 5 %, MEDIUM if ≤ 10 %, otherwise LOW. Input-range warnings (thickness, plate
  size, node count outside training) and leak warnings (mesh seen in training or validation) force LOW.

## 7. Validation protocol and metrics (`src/metrics.py`)

- Field R² per case (clamped at 0), signed peak error in percent, and MAE/RMSE in MPa, reported per case and
  averaged over the 30 blind cases. Calibration is also checked out of sample: the share of blind cases inside
  their band.
- Comparisons are made only against **published** reference numbers. Nothing is submitted to the AIPhysics
  leaderboard.
- Current results and their source files: `docs/results_blind_comparison.md`. The tuned ensemble reaches field
  R² 0.9965 (worst 0.970) and a mean peak error of 2.7 % (worst 8.4 %) on the 30 blind cases
  (`results/validation/all_transolver_ensemble4_20261201-025624_9ddb83b/summary.json`).

## 8. Known limitations

- Ensemble spread can't see a bias that all members share. One 217 mm-hole geometry is 8 % high at the peak,
  outside its calibrated band.
- The calibrated floor (6.35 %) dominates the small spreads, so the grade is honest but barely separates cases.
  A per-case extrapolation signal (e.g. hole size versus the training range) is the next step.
- 2D shell meshes of one geometry family under uniaxial tension only.

## 9. Next scope

- GeoTransolver; then AB-UPT or X-MeshGraphNet if needed.
- An OptiStruct `.fem`/`.h3d` reader with 2D/3D elements.
- Automotive components at concept level.

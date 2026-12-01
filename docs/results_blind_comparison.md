# Blind-test comparison: general mesh models (2026-12-01)

Models trained jointly on all six NAFEMS plate-with-hole packs (Colab T4, fp16, 90-min budget, code `8c53050`),
mesh-grouped split (`data/splits.json`): 124 train / 24 val / 30 blind-test cases. Blind cases were never used for
training or checkpoint selection (verified by geometry). Predictions by `predict.py --blind`.

| Pack | Transolver field R² (min) | Transolver peak err mean (max) | MeshGraphNet field R² (min) | MeshGraphNet peak err mean (max) |
|---|---|---|---|---|
| D1 | 0.984 (0.982) | 4.7 % (6.1 %) | 0.989 (0.982) | 12.0 % (17.0 %) |
| D2 | 0.984 (0.983) | 4.7 % (6.1 %) | 0.990 (0.985) | 11.4 % (15.1 %) |
| D3 | 0.960 (0.938) | 4.8 % (8.7 %) | 0.894 (0.650) | 17.0 % (52.2 %) |
| D4 | 0.984 (0.982) | 4.7 % (6.1 %) | 0.989 (0.982) | 12.0 % (17.0 %) |
| D5 | 0.985 (0.982) | 4.5 % (9.0 %) | 0.984 (0.975) | 4.7 % (7.8 %) |
| D6 | 0.981 (0.952) | 2.3 % (12.7 %) | 0.975 (0.922) | 2.7 % (5.8 %) |
| **All 30** | **0.979 (0.938)** | **3.9 % (12.7 %)** | 0.968 (0.650) | 8.9 % (52.2 %) |

Peak within 5 % / 10 % of FEA: Transolver 22/30 and 29/30; MeshGraphNet 14/30 and 20/30.

Reference (different test sets): D1-only Transolver trained on 13 meshes (laptop CPU, 45 min) blind on 9 cases:
field R² 0.923, peak error 15.8 % — more training geometries matter more than the architecture.

**Decision:** Transolver selected as the general model. MeshGraphNet is slightly smoother on familiar geometry
(D1/D2/D4) but fails to generalise to new plate proportions (D3: R² down to 0.65, peak error up to 52 %).
Next: tune Transolver (lower LR / longer patience) + 3-seed ensemble for uncertainty; GeoTransolver if needed.

## Update: tuned Transolver, 4-seed ensemble (Kaggle 2x T4, code `9ddb83b`)

Learning rate 5e-4 (was 1e-3), patience 200 epochs (was 80), 60 min per seed; same split and 30 blind cases.
Validation overall per seed 0.989–0.991 (first run 0.979).

| Pack | Field R² mean (min) | Peak error mean (max) |
|---|---|---|
| D1 | 0.997 (0.993) | 4.1 % (8.1 %) |
| D2 | 0.997 (0.993) | 4.1 % (8.0 %) |
| D3 | 0.991 (0.970) | 2.8 % (8.4 %) |
| D4 | 0.997 (0.993) | 4.1 % (8.1 %) |
| D5 | 0.999 (0.999) | 0.8 % (1.0 %) |
| D6 | 0.998 (0.996) | 1.5 % (4.7 %) |
| **All 30** | **0.9965 (0.970)** | **2.7 % (8.4 %)** |

vs. first run: field R² 0.979 → 0.9965, mean peak error 3.9 % → 2.7 %, worst peak error 12.7 % → 8.4 %;
peak within 5 % / 10 %: 22 → 25 and 29 → 30 of 30. Ensemble inference: median 2.3 s per case (4 models, CPU).

Note: the 30 blind cases contain 21 unique geometries (D1/D2/D4 share three meshes), so per-geometry statistics
are slightly less favorable than per-case ones.

**Trust grade check:** 28 HIGH, 2 LOW. Both LOW cases are genuinely harder (a D3 case with 8.4 % error, and a
13.4k-node mesh below the training range). But one geometry (d = 217 mm, shared by 4 cases) is graded HIGH with an
8 % peak over-prediction: all four members agree (0.3 % spread) on the same biased answer. Ensemble spread alone
misses shared bias, so the uncertainty needs a calibrated floor from validation residuals (done, below).

### Calibrated trust grade (2026-12-01)

The 95 % peak band is now sqrt(floor² + (1.96 · spread)²), with the floor fitted split-conformally on the 24
**validation** cases (21 meshes; blind cases are refused by the fit). Run on the laptop CPU with the same four
Kaggle checkpoints (`predict.py --val`, then `scripts/calibrate_trust.py`).

- Floor **6.35 %** of the predicted peak; 23 of 24 validation cases inside their band
  (`results/calibration/20261201-025624_9ddb83b/trust_calibration.json`,
  source `results/validation/val_transolver_ensemble4_20261201-025624_9ddb83b/summary.json`).
- Out-of-sample check on the 30 blind cases: **26 of 30 inside their band** (20 of 21 unique meshes). The four
  misses are the one 217 mm-hole geometry: +8.1 % against a ±6.4 % band.
- Grades: **0 HIGH, 28 MEDIUM, 2 LOW** (were 28 HIGH, 2 LOW). The 217 mm cases are no longer graded HIGH.
  The same two cases stay LOW.
- Limitation: the ensemble spreads are small (mostly < 2 %), so the floor dominates and the grade no longer
  separates good cases from bad ones. Validation supports about ±6–7 % on the peak for this ensemble, no tighter.
  Singling out cases like the 217 mm geometry needs a per-case signal, such as an extrapolation check on hole
  size, not a global floor.

Per-case table: `results/validation/all_transolver_ensemble4_20261201-025624_9ddb83b/calibrated.md`.


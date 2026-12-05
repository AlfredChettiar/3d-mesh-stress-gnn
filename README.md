# Mesh-to-stress surrogate: FE stress fields on unseen meshes in seconds

A neural surrogate that predicts the full nodal **max principal stress (S1)** field of a finite-element model
directly from its mesh, on meshes it has never seen, and grades how far each prediction can be trusted.
Output goes straight back into HyperView.

Write-up with all figures: [alfredchettiar.github.io](https://alfredchettiar.github.io) (Project 4).

![Blind D6 case: FEA (left), ensemble prediction (middle), absolute error (right); peak +0.6 %](results/figures/contour_ensemble4_case31_Train638.png)

## Results (30 blind cases, never used for training or model selection)

| Model | Field R² mean (worst) | Peak-stress error mean (worst) |
|---|---|---|
| MeshGraphNet, single run | 0.968 (0.650) | 8.9 % (52.2 %) |
| Transolver, single run | 0.979 (0.938) | 3.9 % (12.7 %) |
| **Transolver, tuned 4-seed ensemble** | **0.9965 (0.970)** | **2.7 % (8.4 %)** |

- 25 of 30 peaks within 5 % of FEA, all 30 within 10 %.
- About 2.3 s per case on a CPU for all four ensemble members (median).
- Calibrated 95 % peak band: 26 of 30 blind peaks fall inside it. Grades: 28 MEDIUM, 2 LOW, none HIGH.
- Transolver was chosen over MeshGraphNet because MeshGraphNet fails on new plate proportions (D3: R² 0.65, peak
  error up to 52 %).

Per-pack tables and their source files: [`docs/results_blind_comparison.md`](docs/results_blind_comparison.md).
Every number comes from a committed file under `results/validation/`.

## How it works

1. **Data:** the public AIPhysics.org NAFEMS plate-with-hole packs D1–D6: 178 FE cases on 140 unique shell
   meshes, varying hole size and position, plate proportions, thickness and mesh density.
2. **Leak-free split:** train / validation / blind test grouped by geometry, because D1, D2 and D4 share meshes
   ([`data/splits.json`](data/splits.json)).
3. **Features:** 11 solver-independent features per node (scaled coordinates, distance to boundary, boundary and
   support flags, load direction, thickness, element type). Target is stress over nominal stress, so one model
   covers all loads and sizes ([`src/meshdata.py`](src/meshdata.py)).
4. **Models:** Transolver (physics attention) and MeshGraphNet (message passing), plain PyTorch
   ([`src/nn/models.py`](src/nn/models.py)); a per-pack POD + Gaussian-process baseline in [`src/model.py`](src/model.py).
5. **Trust:** ensemble spread plus a floor fitted split-conformally on validation cases only gives a 95 % peak
   band and a HIGH / MEDIUM / LOW grade; out-of-range inputs force LOW ([`src/trust.py`](src/trust.py)).
6. **Delivery:** [`predict.py`](predict.py) writes an OptiStruct `.fem` + Altair `.hwascii` for HyperView, a
   `.vtu` for ParaView, and a per-case report.

Full specification: [`SPEC.md`](SPEC.md).

## Run it

Windows: run `setup_windows.bat` once (creates `.venv`, installs CPU PyTorch and `requirements-dev.txt`), then
put the NAFEMS packs under `train/`.

```
# predict one NAFEMS case
predict.bat --case train\plate-with-hole-nafems-d4-train-v1\cases\case3_Train412

# any shell mesh (units mm, N, MPa)
python predict.py --mesh my_plate.vtu --load-N 100000 --thickness-mm 5

# re-run the blind test
python predict.py --blind d1,d2,d3,d4,d5,d6
```

Training: `train_and_validate.bat` locally, or the Kaggle / Colab notebooks in [`notebooks/`](notebooks/).
Tests: `python -m pytest tests`.

## Limitations

- 2D shell plates with a hole under uniaxial tension only; no OptiStruct or 3D components yet.
- Ensemble spread cannot see a bias all members share: one 217 mm-hole geometry is about 8 % high at the peak,
  outside its band. A per-case extrapolation check is the next step.
- The calibrated floor (6.35 %) dominates, so the grade is honest but coarse.

## Next

Per-case extrapolation check, then an OptiStruct `.fem` / `.h3d` reader with 2D and 3D elements, and
GeoTransolver.

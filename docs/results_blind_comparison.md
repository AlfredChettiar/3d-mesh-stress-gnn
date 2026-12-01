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

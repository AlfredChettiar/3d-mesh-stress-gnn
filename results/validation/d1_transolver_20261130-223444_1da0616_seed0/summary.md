# Blind validation of `C:\Users\alfre\Projects\3d-mesh-stress-gnn\runs\d1\transolver\20261130-223444_1da0616_seed0\model.pt`

Cases never used for training or model selection (mesh-grouped split, data/splits.json).

| case | nodes | load N | FEA peak MPa | predicted peak MPa | peak error % | field R² | MAE MPa | mesh status | warnings |
|---|---|---|---|---|---|---|---|---|---|
| case16_Train17 | 27,168 | 100000 | 317.92 | 332.31 | +4.53 | 0.9774 | 5.74 | unseen by this model | 1 |
| case17_Train18 | 25,376 | 100000 | 380.95 | 446.04 | +17.09 | 0.9363 | 10.78 | unseen by this model | 1 |
| case18_Train19 | 28,736 | 100000 | 484.05 | 609.33 | +25.88 | 0.8546 | 19.20 | unseen by this model | 0 |
| case10_Train419 | 28,736 | 94700 | 458.40 | 577.03 | +25.88 | 0.8546 | 18.18 | unseen by this model | 0 |
| case16_Train47 | 27,168 | 84200 | 267.69 | 279.81 | +4.53 | 0.9774 | 4.83 | unseen by this model | 1 |
| case17_Train48 | 25,376 | 10500 | 40.00 | 46.83 | +17.09 | 0.9363 | 1.13 | unseen by this model | 1 |
| case18_Train49 | 28,736 | 57900 | 280.27 | 352.80 | +25.88 | 0.8546 | 11.11 | unseen by this model | 0 |
| case8_Train417 | 27,168 | 63200 | 200.92 | 210.02 | +4.53 | 0.9774 | 3.63 | unseen by this model | 1 |
| case9_Train418 | 25,376 | 31600 | 120.38 | 140.95 | +17.09 | 0.9363 | 3.40 | unseen by this model | 1 |

**Mean field R² 0.9228, mean |peak error| 15.83 % over 9 blind cases.**

Each case folder holds model.fem + results.hwascii (HyperView), prediction.vtu and report.md.

# Blind validation of `runs\all\mgn\20261130-171824_8c53050_seed0\model.pt`

Cases never used for training or model selection (mesh-grouped split, data/splits.json).

| case | nodes | load N | FEA peak MPa | predicted peak MPa | peak error % | field R² | MAE MPa | mesh status | warnings |
|---|---|---|---|---|---|---|---|---|---|
| case16_Train17 | 27,168 | 100000 | 317.92 | 333.78 | +4.99 | 0.9948 | 3.00 | unseen by this model | 0 |
| case17_Train18 | 25,376 | 100000 | 380.95 | 434.48 | +14.05 | 0.9891 | 5.05 | unseen by this model | 0 |
| case18_Train19 | 28,736 | 100000 | 484.05 | 566.42 | +17.01 | 0.9821 | 7.64 | unseen by this model | 0 |
| case11_Train22 | 27,168 | 100000 | 794.79 | 843.07 | +6.07 | 0.9942 | 7.88 | unseen by this model | 0 |
| case13_Train24 | 25,376 | 100000 | 253.96 | 287.10 | +13.05 | 0.9903 | 3.22 | unseen by this model | 0 |
| case14_Train25 | 28,736 | 100000 | 242.03 | 278.56 | +15.09 | 0.9853 | 3.61 | unseen by this model | 0 |
| case11_Train32 | 97,652 | 100000 | 65.76 | 69.98 | +6.41 | 0.9565 | 1.13 | unseen by this model | 0 |
| case14_Train35 | 56,824 | 100000 | 58.14 | 58.43 | +0.49 | 0.9218 | 1.07 | unseen by this model | 0 |
| case17_Train38 | 40,032 | 100000 | 204.05 | 217.94 | +6.81 | 0.9851 | 3.52 | unseen by this model | 0 |
| case18_Train39 | 13,408 | 100000 | 699.38 | 334.16 | -52.22 | 0.6501 | 61.61 | unseen by this model | 1 |
| case7_Train316 | 23,528 | 100000 | 116.45 | 138.49 | +18.93 | 0.9582 | 4.48 | unseen by this model | 0 |
| case10_Train419 | 28,736 | 94700 | 458.40 | 536.40 | +17.01 | 0.9821 | 7.24 | unseen by this model | 0 |
| case16_Train47 | 27,168 | 84200 | 267.69 | 281.04 | +4.99 | 0.9948 | 2.53 | unseen by this model | 0 |
| case17_Train48 | 25,376 | 10500 | 40.00 | 45.62 | +14.05 | 0.9891 | 0.53 | unseen by this model | 0 |
| case18_Train49 | 28,736 | 57900 | 280.27 | 327.95 | +17.01 | 0.9821 | 4.43 | unseen by this model | 0 |
| case8_Train417 | 27,168 | 63200 | 200.92 | 210.95 | +4.99 | 0.9948 | 1.90 | unseen by this model | 0 |
| case9_Train418 | 25,376 | 31600 | 120.38 | 137.30 | +14.05 | 0.9891 | 1.59 | unseen by this model | 0 |
| case12_Train54 | 31,822 | 100000 | 197.94 | 202.24 | +2.17 | 0.9754 | 3.07 | unseen by this model | 0 |
| case16_Train58 | 36,944 | 100000 | 245.95 | 236.04 | -4.03 | 0.9840 | 3.87 | unseen by this model | 0 |
| case2_Train512 | 40,772 | 100000 | 348.14 | 375.43 | +7.84 | 0.9916 | 4.97 | unseen by this model | 0 |
| case1_Train610 | 56,344 | 30000 | 6.79 | 6.99 | +2.96 | 0.9222 | 0.16 | unseen by this model | 0 |
| case28_Train635 | 90,976 | 80000 | 22.88 | 23.85 | +4.21 | 0.9908 | 0.26 | unseen by this model | 0 |
| case31_Train638 | 64,166 | 76363.6 | 145.63 | 153.31 | +5.27 | 0.9649 | 2.70 | unseen by this model | 0 |
| case37_Train645 | 39,924 | 62727.3 | 71.08 | 66.98 | -5.77 | 0.9776 | 1.50 | unseen by this model | 0 |
| case39_Train648 | 38,704 | 61818.2 | 29.24 | 29.82 | +1.96 | 0.9688 | 0.33 | unseen by this model | 0 |
| case44_Train656 | 120,984 | 43636.4 | 11.67 | 11.61 | -0.56 | 0.9790 | 0.21 | unseen by this model | 0 |
| case53_Train666 | 73,580 | 45454.6 | 12.62 | 13.11 | +3.89 | 0.9843 | 0.18 | unseen by this model | 0 |
| case67_Train683 | 91,068 | 22727.3 | 8.43 | 8.46 | +0.35 | 0.9799 | 0.11 | unseen by this model | 0 |
| case73_Train689 | 33,848 | 64545.4 | 61.28 | 61.62 | +0.55 | 0.9957 | 0.62 | unseen by this model | 0 |
| case9_Train617 | 74,512 | 51818.2 | 11.98 | 12.16 | +1.46 | 0.9884 | 0.17 | unseen by this model | 0 |

**Mean field R² 0.9681, mean |peak error| 8.94 % over 30 blind cases.**

Each case folder holds model.fem + results.hwascii (HyperView), prediction.vtu and report.md.

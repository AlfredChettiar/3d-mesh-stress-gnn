# Blind validation of `runs\all\transolver\20261130-165157_8c53050_seed0\model.pt`

Cases never used for training or model selection (mesh-grouped split, data/splits.json).

| case | nodes | load N | FEA peak MPa | predicted peak MPa | peak error % | field R² | MAE MPa | mesh status | warnings |
|---|---|---|---|---|---|---|---|---|---|
| case16_Train17 | 27,168 | 100000 | 317.92 | 298.56 | -6.09 | 0.9824 | 6.01 | unseen by this model | 0 |
| case17_Train18 | 25,376 | 100000 | 380.95 | 366.76 | -3.72 | 0.9846 | 6.87 | unseen by this model | 0 |
| case18_Train19 | 28,736 | 100000 | 484.05 | 504.93 | +4.31 | 0.9858 | 7.80 | unseen by this model | 0 |
| case11_Train22 | 27,168 | 100000 | 794.79 | 746.72 | -6.05 | 0.9825 | 15.02 | unseen by this model | 0 |
| case13_Train24 | 25,376 | 100000 | 253.96 | 244.37 | -3.78 | 0.9845 | 4.59 | unseen by this model | 0 |
| case14_Train25 | 28,736 | 100000 | 242.03 | 251.99 | +4.11 | 0.9855 | 3.94 | unseen by this model | 0 |
| case11_Train32 | 97,652 | 100000 | 65.76 | 67.58 | +2.77 | 0.9486 | 1.00 | unseen by this model | 0 |
| case14_Train35 | 56,824 | 100000 | 58.14 | 56.65 | -2.57 | 0.9382 | 1.07 | unseen by this model | 0 |
| case17_Train38 | 40,032 | 100000 | 204.05 | 194.51 | -4.68 | 0.9842 | 3.93 | unseen by this model | 0 |
| case18_Train39 | 13,408 | 100000 | 699.38 | 661.78 | -5.38 | 0.9588 | 21.90 | unseen by this model | 1 |
| case7_Train316 | 23,528 | 100000 | 116.45 | 126.53 | +8.65 | 0.9689 | 3.99 | unseen by this model | 0 |
| case10_Train419 | 28,736 | 94700 | 458.40 | 478.17 | +4.31 | 0.9858 | 7.39 | unseen by this model | 0 |
| case16_Train47 | 27,168 | 84200 | 267.69 | 251.39 | -6.09 | 0.9824 | 5.06 | unseen by this model | 0 |
| case17_Train48 | 25,376 | 10500 | 40.00 | 38.51 | -3.72 | 0.9846 | 0.72 | unseen by this model | 0 |
| case18_Train49 | 28,736 | 57900 | 280.27 | 292.36 | +4.31 | 0.9858 | 4.52 | unseen by this model | 0 |
| case8_Train417 | 27,168 | 63200 | 200.92 | 188.69 | -6.09 | 0.9824 | 3.80 | unseen by this model | 0 |
| case9_Train418 | 25,376 | 31600 | 120.38 | 115.90 | -3.72 | 0.9846 | 2.17 | unseen by this model | 0 |
| case12_Train54 | 31,822 | 100000 | 197.94 | 203.62 | +2.87 | 0.9877 | 2.68 | unseen by this model | 0 |
| case16_Train58 | 36,944 | 100000 | 245.95 | 241.98 | -1.61 | 0.9822 | 4.70 | unseen by this model | 0 |
| case2_Train512 | 40,772 | 100000 | 348.14 | 316.96 | -8.96 | 0.9848 | 6.41 | unseen by this model | 0 |
| case1_Train610 | 56,344 | 30000 | 6.79 | 6.79 | +0.03 | 0.9796 | 0.11 | unseen by this model | 0 |
| case28_Train635 | 90,976 | 80000 | 22.88 | 22.85 | -0.13 | 0.9859 | 0.35 | unseen by this model | 0 |
| case31_Train638 | 64,166 | 76363.6 | 145.63 | 150.12 | +3.08 | 0.9524 | 3.54 | unseen by this model | 0 |
| case37_Train645 | 39,924 | 62727.3 | 71.08 | 62.09 | -12.65 | 0.9759 | 1.74 | unseen by this model | 0 |
| case39_Train648 | 38,704 | 61818.2 | 29.24 | 29.38 | +0.46 | 0.9838 | 0.34 | unseen by this model | 0 |
| case44_Train656 | 120,984 | 43636.4 | 11.67 | 11.20 | -4.10 | 0.9862 | 0.18 | unseen by this model | 0 |
| case53_Train666 | 73,580 | 45454.6 | 12.62 | 12.81 | +1.55 | 0.9802 | 0.23 | unseen by this model | 0 |
| case67_Train683 | 91,068 | 22727.3 | 8.43 | 8.43 | +0.03 | 0.9880 | 0.10 | unseen by this model | 0 |
| case73_Train689 | 33,848 | 64545.4 | 61.28 | 61.06 | -0.37 | 0.9927 | 0.81 | unseen by this model | 0 |
| case9_Train617 | 74,512 | 51818.2 | 11.98 | 11.93 | -0.43 | 0.9880 | 0.17 | unseen by this model | 0 |

**Mean field R² 0.9792, mean |peak error| 3.89 % over 30 blind cases.**

Each case folder holds model.fem + results.hwascii (HyperView), prediction.vtu and report.md.

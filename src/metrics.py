"""AIPhysics.org scoring metrics (stresses in MPa)."""
from __future__ import annotations

import numpy as np


def accuracy(pred: float, true: float) -> float:
    """max(0, 1 - |pred - true| / |true|) -- the site's global-quantity accuracy."""
    return max(0.0, 1.0 - abs(pred - true) / abs(true))


def case_metrics(pred: np.ndarray, true: np.ndarray, pred_peak: float, true_peak: float,
                 pred_ktn: float | None = None, true_ktn: float | None = None) -> dict:
    """Per-case nodal and global metrics; R^2 clamped at 0 as on the leaderboard."""
    err = pred - true
    ss_tot = float(((true - true.mean()) ** 2).sum())
    i = int(np.argmax(true))
    return {"r2": max(0.0, 1.0 - float((err ** 2).sum()) / ss_tot),
            "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "me": float(err.mean()), "ae_in_peak": float(abs(pred.max() - true.max())),
            "ae_at_peak": float(abs(pred[i] - true[i])),
            "acc_peak": accuracy(pred_peak, true_peak),
            "acc_ktn": None if true_ktn is None or pred_ktn is None else accuracy(pred_ktn, true_ktn)}


def aggregate(rows: list[dict]) -> dict:
    """Global = mean accuracy over cases and global metrics; Field = mean R^2; Overall = sqrt(G F)."""
    accs = [r["acc_peak"] for r in rows] + [r["acc_ktn"] for r in rows if r["acc_ktn"] is not None]
    g, f = float(np.mean(accs)), float(np.mean([r["r2"] for r in rows]))
    return {"global": g, "field": f, "overall": float(np.sqrt(g * f)),
            "mae": float(np.mean([r["mae"] for r in rows])), "rmse": float(np.mean([r["rmse"] for r in rows])),
            "ae_in_peak": float(np.mean([r["ae_in_peak"] for r in rows])),
            "worst_r2": float(np.min([r["r2"] for r in rows])),
            "worst_acc_peak": float(np.min([r["acc_peak"] for r in rows]))}

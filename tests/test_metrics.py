import numpy as np

from src.metrics import aggregate, case_metrics


def test_perfect_and_floored():
    t = np.array([1.0, 2.0, 3.0])
    m = case_metrics(t, t, 3.0, 3.0, 2.0, 2.0)
    assert m["r2"] == 1 and m["acc_peak"] == 1 and m["acc_ktn"] == 1
    bad = case_metrics(3 * t, t, 9.0, 3.0)
    assert bad["r2"] == 0 and bad["acc_peak"] == 0


def test_overall_is_geometric_mean():
    rows = [{"r2": 0.81, "acc_peak": 1.0, "acc_ktn": None, "mae": 0, "rmse": 0, "ae_in_peak": 0}]
    assert abs(aggregate(rows)["overall"] - 0.9) < 1e-12

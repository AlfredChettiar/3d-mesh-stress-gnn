import numpy as np

from src.physics import complete_params, heywood_ktn, kirsch_s1, sigma_nom


def test_sigma_nom_case0():
    p = complete_params({"d_mm": 30, "F_N": 1e5, "W_mm": 300, "t_mm": 5})
    assert abs(sigma_nom(p) - 1e5 / (270 * 5)) < 1e-12


def test_kirsch_peak_is_three():
    assert abs(kirsch_s1(np.array([1.0]), np.array([np.pi / 2]), 1.0, 1.0)[0] - 3.0) < 1e-12


def test_heywood_bounds():
    k = heywood_ktn(np.linspace(0, 0.9, 10))
    assert np.all((k >= 1) & (k <= 4))


def test_complete_params_casts_and_drops():
    p = complete_params({"d_mm": 30, "junk": 1})
    assert p["d_mm"] == 30.0 and isinstance(p["d_mm"], float) and "junk" not in p

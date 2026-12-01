import numpy as np

from src.gp import fit_gp


def test_interpolates_smooth_1d():
    x = np.linspace(0, 1, 15)[:, None]
    gp = fit_gp(x, np.sin(4 * x[:, 0]), seed=1)
    xs = np.linspace(0.03, 0.97, 7)[:, None]
    m, s = gp.predict(xs)
    assert np.abs(m - np.sin(4 * xs[:, 0])).max() < 1e-3 and np.all(s >= 0)


def test_std_grows_away_from_data():
    x = np.linspace(0, 0.5, 8)[:, None]
    gp = fit_gp(x, x[:, 0] ** 2, seed=0)
    assert gp.predict(np.array([[1.0]]))[1][0] > gp.predict(np.array([[0.25]]))[1][0]

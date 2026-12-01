import sys

import numpy as np
import pytest

from src.model import PlateSurrogate, SurrogateConfig


@pytest.fixture(scope="module")
def model(d1_cases):
    return PlateSurrogate(SurrogateConfig(gp_restarts=2, gp_iters=150)).fit(d1_cases)


def _r2(p, t):
    return 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()


def test_reproduces_training_case(model, d1_cases):
    c = d1_cases[3]
    pr = model.predict(c.points, c.params)
    assert _r2(pr.s1, c.s1) > 0.999 and abs(pr.peak - c.peak) / c.peak < 0.01
    assert pr.s1.dtype == np.float64 and len(pr.s1) == len(c.points)


def test_linear_in_load(model, d1_cases):
    c = d1_cases[0]
    a = model.predict(c.points, c.params)
    b = model.predict(c.points, {**c.params, "F_N": 2 * c.params["F_N"]})
    assert np.allclose(b.s1, 2 * a.s1) and abs(b.peak - 2 * a.peak) < 1e-9


def test_save_load_numpy_only(model, d1_cases, tmp_path, monkeypatch):
    model.save(tmp_path / "m.npz")
    for mod in ("scipy", "sklearn"):
        monkeypatch.setitem(sys.modules, mod, None)
    m2 = PlateSurrogate.load(tmp_path / "m.npz")
    c = d1_cases[0]
    assert np.allclose(m2.predict(c.points, c.params).s1, model.predict(c.points, c.params).s1, rtol=1e-5)


def test_int_and_missing_params(model, d1_cases):
    c = d1_cases[0]
    full = model.predict(c.points, c.params)
    p = {k: int(v) for k, v in c.params.items() if k != "offset_z_mm"}
    p["extra"] = 1
    assert np.allclose(model.predict(c.points, p).s1, full.s1)


def test_extrapolation_finite(model, d1_cases):
    c = d1_cases[0]
    pr = model.predict(c.points, {**c.params, "d_mm": 15.0})
    assert np.all(np.isfinite(pr.s1)) and np.isfinite(pr.peak) and np.all(pr.s1_std >= 0)

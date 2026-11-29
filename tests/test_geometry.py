import numpy as np

from src.geometry import detect_params, fit_frame, grid_lookup, rasterize, to_reference
from src.physics import sigma_nom


def test_reference_extremes(d1_cases):
    c = d1_cases[0]
    f = fit_frame(c.points, c.params)
    sig, _ = to_reference(c.points, f)
    r = np.hypot(c.points[:, f.iu] - f.cu, c.points[:, f.iv] - f.cv)
    assert sig[np.abs(r - f.R) < 1e-6 * f.R].max() < 0.04
    corner = np.argmax(np.abs(c.points[:, f.iu]) + np.abs(c.points[:, f.iv]))
    assert sig[corner] > 0.999


def test_translation_and_plane_swap_invariant(d1_cases):
    c = d1_cases[0]
    a = to_reference(c.points, fit_frame(c.points, c.params))
    moved = c.points[:, [2, 0, 1]] * np.array([1, 1, 1]) + np.array([5.0, -7.0, 3.0])  # plate now in x-z plane
    b = to_reference(moved, fit_frame(moved, c.params))
    assert np.allclose(a[0], b[0], atol=1e-9) and np.allclose(a[1], b[1], atol=1e-9)


def test_clamped_and_finite(d1_cases):
    c = d1_cases[0]
    f = fit_frame(c.points, c.params)
    probe = np.array([[0.0, f.cu, f.cv], [0.0, f.cu + f.u_hi + 1e-3, f.cv]])
    sig, th = to_reference(probe, f)
    assert np.all(np.isfinite(sig)) and np.all((sig >= 0) & (sig <= 1)) and np.all(np.isfinite(th))


def test_detect_params(d1_cases):
    c = d1_cases[0]
    p = detect_params(c.points)
    for k in ("d_mm", "W_mm", "L_mm"):
        assert abs(p[k] - c.params[k]) / c.params[k] < 0.01


def test_raster_roundtrip(d1_cases):
    c = d1_cases[0]
    f = fit_frame(c.points, c.params)
    sig, th = to_reference(c.points, f)
    sn = sigma_nom(c.params)
    back = grid_lookup(rasterize(sig, th, c.tris, c.s1 / sn), sig, th) * sn
    e = back - c.s1
    assert 1 - (e ** 2).sum() / ((c.s1 - c.s1.mean()) ** 2).sum() > 0.9999


def test_load_axis_follows_params_when_plate_is_wide():
    rng = np.random.default_rng(0)
    pts = np.column_stack([np.zeros(500), rng.uniform(-450, 450, 500), rng.uniform(-200, 200, 500)])
    from src.geometry import plate_axes
    assert plate_axes(pts, {"W_mm": 900.0, "L_mm": 400.0}) == (1, 2)
    assert plate_axes(pts, None) == (2, 1)

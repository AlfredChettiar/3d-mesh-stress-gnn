import numpy as np

from src.meshdata import build_features, edges_from_tris, from_nafems_case


def test_free_edges_of_two_triangles():
    _, counts = edges_from_tris(np.array([[0, 1, 2], [1, 3, 2]]))
    assert sorted(counts.tolist()) == [1, 1, 1, 1, 2]


def test_case0_features(d1_cases):
    c = next(k for k in d1_cases if k.name == "case0_Train11")
    s = from_nafems_case(c)
    f = build_features(s)
    assert f.x.shape == (len(c.points), 11) and np.isfinite(f.x).all()
    assert abs(f.sigma_ref - 1e5 / (300 * 5)) / f.sigma_ref < 1e-6       # gross-section stress
    assert s.fixed.sum() > 10 and (s.load_dir[:, 2] > 0).sum() > 10
    assert f.x[f.x[:, 4] > 0, 3].max() < 1e-12                         # boundary nodes: distance 0
    hole = np.hypot(c.points[:, 1], c.points[:, 2]) < 15.0 + 1e-6
    assert f.x[hole, 4].all()                                          # hole edge is a free boundary


def test_features_scale_invariant(d1_cases):
    c = d1_cases[0]
    s = from_nafems_case(c)
    a = build_features(s)
    s.points = s.points * 2.0 + 7.0
    s.thickness *= 2.0
    b = build_features(s)
    assert np.allclose(a.x, b.x, atol=1e-6) and abs(b.sigma_ref - a.sigma_ref / 4) < 1e-9

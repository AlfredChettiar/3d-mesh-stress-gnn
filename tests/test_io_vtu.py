import numpy as np

from src.io_vtu import read_vtk_xml, triangulate, write_vtu


def test_roundtrip(tmp_path):
    pts = np.random.default_rng(0).normal(size=(5, 3))
    tri = np.array([[0, 1, 2], [2, 3, 4]])
    write_vtu(tmp_path / "m.vtu", pts, tri, {"S": np.arange(5.0)})
    m = read_vtk_xml(tmp_path / "m.vtu")
    assert np.allclose(m["points"], pts) and np.allclose(m["point_data"]["S"], np.arange(5.0))
    assert np.array_equal(triangulate(m["connectivity"], m["offsets"], m["types"]), tri)


def test_quad8_split():
    conn, offs, types = np.arange(8), np.array([8]), np.array([23])
    assert triangulate(conn, offs, types).shape == (6, 3)


def test_case0_matches_report(d1_cases):
    c = next(k for k in d1_cases if k.name == "case0_Train11")
    assert c.points.shape == (53516, 3)
    assert abs(c.s1.max() - 196.30075073242188) < 1e-6 and c.ktn == 2.65006

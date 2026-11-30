import numpy as np

from src.export_hw import write_fem, write_hwascii


def test_fem_and_hwascii(tmp_path):
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    write_fem(tmp_path / "m.fem", pts, tri, 5.0)
    fem = (tmp_path / "m.fem").read_text().splitlines()
    assert sum(l.startswith("GRID,") for l in fem) == 4 and sum(l.startswith("CTRIA3,") for l in fem) == 2
    assert "CTRIA3,2,1,2,4,3" in fem and fem[-1] == "ENDDATA"
    write_hwascii(tmp_path / "r.hwascii", {"S1 predicted [MPa]": np.arange(4.0), "Abs error [MPa]": np.ones(4)})
    txt = (tmp_path / "r.hwascii").read_text().splitlines()
    assert txt[0] == "ALTAIR ASCII FILE" and txt.count("$BINDING = NODE") == 2
    assert "$RESULT_TYPE = S1 predicted [MPa](s)" in txt and "4 3.000000E+00" in txt

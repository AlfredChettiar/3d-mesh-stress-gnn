"""Writers for Altair HyperView: OptiStruct/Nastran bulk model (.fem) + generic ASCII results (.hwascii).

Node IDs are 1..N in point order in both files, so HyperView binds the results to the model.
.hwascii syntax follows Altair's Generic ASCII Reader docs (ALTAIR ASCII FILE, $SUBCASE, $BINDING = NODE,
$COLUMN_INFO = ENTITY_ID, $RESULT_TYPE = <label>(s)). Units: mm, MPa.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

STEEL = {"E_MPa": 210000.0, "nu": 0.3, "rho_t_per_mm3": 7.85e-9}


def write_fem(path: str | Path, points: np.ndarray, tris: np.ndarray, thickness_mm: float, title: str = "") -> None:
    """Free-field bulk data: GRID, CTRIA3, PSHELL (thickness in mm), MAT1 (steel, MPa)."""
    lines = [f"$ {title}", "$ Written by 3d-mesh-stress-gnn predict.py (geometry for viewing ML results)", "BEGIN BULK",
             f"PSHELL,1,1,{thickness_mm:.6g},1,,1",
             f"MAT1,1,{STEEL['E_MPa']:.6g},,{STEEL['nu']},{STEEL['rho_t_per_mm3']:.6g}"]
    lines += [f"GRID,{i + 1},,{x:.8g},{y:.8g},{z:.8g}" for i, (x, y, z) in enumerate(np.asarray(points, float))]
    lines += [f"CTRIA3,{e + 1},1,{a + 1},{b + 1},{c + 1}" for e, (a, b, c) in enumerate(np.asarray(tris, int))]
    lines.append("ENDDATA")
    Path(path).write_text("\n".join(lines) + "\n")


def write_hwascii(path: str | Path, fields: dict[str, np.ndarray], title: str = "ML prediction") -> None:
    """One nodal scalar block per field; labels like 'S1 predicted [MPa]'."""
    out = ["ALTAIR ASCII FILE", f"$TITLE = {title}"]
    for label, values in fields.items():
        v = np.asarray(values, float)
        if not np.isfinite(v).all():
            raise ValueError(f"{label}: non-finite values")
        out += [f'$SUBCASE = 1 "{title}"', "$BINDING = NODE", "$COLUMN_INFO = ENTITY_ID", f"$RESULT_TYPE = {label}(s)"]
        out += [f"{i + 1} {x:.6E}" for i, x in enumerate(v)]
    Path(path).write_text("\n".join(out) + "\n")

"""Load AIPhysics.org NAFEMS plate-with-hole training cases (mm, N, MPa)."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.io_vtu import read_vtk_xml, triangulate

PARAM_KEYS = ("d_mm", "t_mm", "L_mm", "W_mm", "offset_w_mm", "offset_z_mm", "F_N")
FIELD = "S_Principal_Max"


@dataclass
class Case:
    """One FEA case: node coordinates (mm), triangles, nodal S1 (MPa), inputs and globals."""
    name: str
    points: np.ndarray
    tris: np.ndarray
    s1: np.ndarray
    params: dict[str, float]
    peak: float
    ktn: float | None


def read_yml_scalars(path: str | Path) -> dict[str, float | str]:
    """Parse flat ``key: value`` YAML (case_data.yml) without PyYAML."""
    out: dict[str, float | str] = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line and not line.startswith((" ", "-", "#")):
            k, v = (x.strip() for x in line.split(":", 1))
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v.strip("'\"")
    return out


def load_case(case_dir: str | Path) -> Case:
    """Load one case folder (``<nafems_case>.vtu`` + ``case_data.yml``)."""
    case_dir = Path(case_dir)
    meta = read_yml_scalars(case_dir / "case_data.yml")
    vtu = case_dir / f"{meta.get('nafems_case', '')}.vtu"
    if not vtu.exists():
        vtu = next(case_dir.glob("*.vtu"))
    m = read_vtk_xml(vtu)
    ktn = meta.get("Ktn_measured")
    return Case(name=case_dir.name, points=m["points"],
                tris=triangulate(m["connectivity"], m["offsets"], m["types"]),
                s1=np.asarray(m["point_data"][FIELD], np.float64),
                params={k: float(meta[k]) for k in PARAM_KEYS},
                peak=float(meta["peak_S1_MPa"]),
                ktn=None if ktn in (None, "", "nan") else float(ktn))


def load_pack(pack_dir: str | Path, cache: str | Path | None = None) -> list[Case]:
    """Load every training case listed in ``training.csv``; optional npz cache for speed."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return [Case(name=c["name"], points=z[f"{i}_p"], tris=z[f"{i}_t"], s1=z[f"{i}_s"],
                     params=c["params"], peak=c["peak"], ktn=c["ktn"]) for i, c in enumerate(meta)]
    pack_dir = Path(pack_dir)
    with open(pack_dir / "training.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split", "train") == "train"]
    cases = [load_case(pack_dir / r["case_path"]) for r in sorted(rows, key=lambda r: r["case_path"])]
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for i, c in enumerate(cases):
            arrays.update({f"{i}_p": c.points, f"{i}_t": c.tris, f"{i}_s": c.s1})
        meta = [{"name": c.name, "params": c.params, "peak": c.peak, "ktn": c.ktn} for c in cases]
        np.savez_compressed(cache, meta=json.dumps(meta), **arrays)
    return cases

"""Solver-independent mesh sample + general node features for mesh-based surrogates.

Nothing here is specific to plates with holes: a sample is nodes, triangulated surface cells (shells) or
element edges, boundary-condition flags, a load and a thickness. Readers convert solver files into this
format (NAFEMS VTU now; OptiStruct .fem + results later). Units: mm, N, MPa.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURE_NAMES = ("x", "y", "z", "dist_boundary", "on_boundary", "fixed", "load_x", "load_y", "load_z",
                 "thickness", "is_shell")


@dataclass
class MeshSample:
    """One FE model: geometry, connectivity, BCs, load and (optionally) the target nodal stress."""
    name: str
    points: np.ndarray            # (N,3) mm
    tris: np.ndarray              # (M,3) triangulated shell surface (node indices)
    fixed: np.ndarray             # (N,) bool, any DOF constrained
    load_dir: np.ndarray          # (N,3) unit load direction on loaded nodes, 0 elsewhere
    load_N: float                 # total applied load, N
    thickness: float              # shell thickness, mm (0 for solids)
    target: np.ndarray | None = None   # (N,) max principal stress, MPa
    meta: dict = field(default_factory=dict)   # benchmark info (never a model input)


def edges_from_tris(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges (E,2) and a per-edge use count (1 = free boundary edge)."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return uniq, counts


def tension_sample(name: str, points: np.ndarray, tris: np.ndarray, load_N: float, thickness_mm: float,
                   load_axis: int = 2, target: np.ndarray | None = None, meta: dict | None = None) -> MeshSample:
    """Shell in tension along ``load_axis``: min edge held, max edge pulled uniformly (NAFEMS convention)."""
    a = points[:, load_axis]
    tol = 1e-6 * np.ptp(a)
    fixed = a <= a.min() + tol
    loaded = a >= a.max() - tol
    load_dir = np.zeros_like(points)
    load_dir[loaded, load_axis] = 1.0
    return MeshSample(name=name, points=points, tris=tris, fixed=fixed, load_dir=load_dir, load_N=float(load_N),
                      thickness=float(thickness_mm), target=target, meta=meta or {})


def from_nafems_case(case, load_axis: int = 2) -> MeshSample:
    """NAFEMS plate packs: min-z edge held in z, max-z edge pulled uniformly in +z (checked on U)."""
    return tension_sample(case.name, case.points, case.tris, case.params["F_N"], case.params["t_mm"], load_axis,
                          target=case.s1, meta={"params": case.params, "peak": case.peak, "ktn": case.ktn})


def _nearest_dist(a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> np.ndarray:
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        d = a[i:i + chunk, None, :] - b[None, :, :]
        out[i:i + chunk] = np.sqrt(np.einsum("ijk,ijk->ij", d, d).min(1))
    return out


@dataclass
class Features:
    """Model inputs for one sample: node features (N,F), graph edges and the stress scale."""
    x: np.ndarray            # (N, F) float32
    edges: np.ndarray        # (E, 2) undirected
    edge_attr: np.ndarray    # (E, 4) float32: dx, dy, dz, length (scaled)
    sigma_ref: float         # MPa; target = S1 / sigma_ref
    l_ref: float             # mm, bounding-box diagonal


def build_features(s: MeshSample) -> Features:
    """General node features; coordinates and distances scaled by the bounding-box diagonal."""
    pts = s.points
    centre = (pts.min(0) + pts.max(0)) / 2
    l_ref = float(np.linalg.norm(np.ptp(pts, axis=0)))
    xyz = (pts - centre) / l_ref
    edges, counts = edges_from_tris(s.tris)
    free = edges[counts == 1]
    on_b = np.zeros(len(pts), bool)
    on_b[free.ravel()] = True
    dist = _nearest_dist(pts, pts[on_b]) / l_ref
    loaded = np.abs(s.load_dir).sum(1) > 0
    lf = free[loaded[free[:, 0]] & loaded[free[:, 1]]]
    loaded_len = float(np.linalg.norm(pts[lf[:, 0]] - pts[lf[:, 1]], axis=1).sum())
    if loaded_len <= 0 or s.thickness <= 0:
        raise ValueError(f"{s.name}: cannot form sigma_ref (loaded length {loaded_len}, t {s.thickness})")
    sigma_ref = s.load_N / (loaded_len * s.thickness)
    x = np.column_stack([xyz, dist, on_b, s.fixed, s.load_dir,
                         np.full(len(pts), s.thickness / l_ref), np.full(len(pts), float(s.thickness > 0))])
    d = (pts[edges[:, 1]] - pts[edges[:, 0]]) / l_ref
    ea = np.column_stack([d, np.linalg.norm(d, axis=1)])
    if not (np.isfinite(x).all() and np.isfinite(ea).all()):
        raise ValueError(f"{s.name}: non-finite features")
    return Features(x.astype(np.float32), edges.astype(np.int64), ea.astype(np.float32), float(sigma_ref), l_ref)

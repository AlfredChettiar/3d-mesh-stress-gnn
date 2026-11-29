"""Map any plate-with-hole mesh onto a fixed reference domain (sigma, theta).

theta: polar angle around the hole centre, measured from the width axis (rad, [-pi, pi)).
s:     0 on the hole edge, 1 on the plate outer edge along the same ray; sigma = sqrt(s)
       gives a regular grid that is finest at the hole edge where gradients peak.
All lengths in mm. The plate must be planar and axis-aligned (as in the NAFEMS packs).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NS, NT = 96, 360
SIGMA = np.linspace(0.0, 1.0, NS)
THETA = -np.pi + 2 * np.pi * np.arange(NT) / NT


@dataclass(frozen=True)
class PlateFrame:
    """In-plane axes (global indices), hole centre (mm, in-plane), radius and plate bounds."""
    iu: int          # width axis index
    iv: int          # length / load axis index
    cu: float
    cv: float
    R: float
    u_lo: float      # plate edges relative to the hole centre (mm)
    u_hi: float
    v_lo: float
    v_hi: float


def plate_axes(points: np.ndarray, params: dict[str, float] | None = None) -> tuple[int, int]:
    """(width axis, length/load axis) global indices.

    With params, the axes are matched to W_mm / L_mm (the load is along L even when L < W);
    ties (square plates) keep the NAFEMS convention: load along the higher-index axis (z).
    Without params, the longer in-plane side is taken as the load direction.
    Raises if the plate is not planar and axis-aligned.
    """
    ext = np.ptp(points, axis=0)
    normal = int(np.argmin(ext))
    if ext[normal] > 1e-3 * ext.max():
        raise ValueError("mesh is not a planar, axis-aligned plate")
    a, b = [i for i in range(3) if i != normal]
    if params is not None:
        W, L = params["W_mm"], params["L_mm"]
        keep = abs(ext[a] - W) + abs(ext[b] - L) <= abs(ext[b] - W) + abs(ext[a] - L) + 1e-6 * (W + L)
        return (a, b) if keep else (b, a)
    return (a, b) if ext[a] <= ext[b] * (1 + 1e-9) else (b, a)


def _circle_fit(uv: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.column_stack([2 * uv, np.ones(len(uv))])
    sol = np.linalg.lstsq(A, (uv ** 2).sum(1), rcond=None)[0]
    return sol[:2], float(np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2))


def _ring_nodes(uv: np.ndarray, c: np.ndarray, nbins: int = 180) -> np.ndarray:
    d = uv - c
    r = np.hypot(d[:, 0], d[:, 1])
    b = ((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
    order = np.lexsort((r, b))
    first = order[np.r_[True, b[order][1:] != b[order][:-1]]]
    return uv[first]


def _largest_empty_circle(uv: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    gu, gv = np.meshgrid(np.linspace(lo[0], hi[0], 60)[1:-1], np.linspace(lo[1], hi[1], 120)[1:-1])
    cand = np.column_stack([gu.ravel(), gv.ravel()])
    best = np.full(len(cand), np.inf)
    for k in range(0, len(uv), 4000):
        diff = cand[:, None, :] - uv[None, k:k + 4000, :]
        best = np.minimum(best, np.einsum("ijk,ijk->ij", diff, diff).min(1))
    return cand[int(np.argmax(best))]


def fit_frame(points: np.ndarray, params: dict[str, float] | None = None) -> PlateFrame:
    """Build the reference frame; hole centre from params (verified on the mesh) or detected."""
    iu, iv = plate_axes(points, params)
    uv = points[:, [iu, iv]]
    lo, hi = uv.min(0), uv.max(0)
    c0 = None
    if params is not None:
        c0 = (lo + hi) / 2 + np.array([params["offset_w_mm"], params["offset_z_mm"]])
        if np.hypot(*(uv - c0).T).min() < 0.5 * params["d_mm"] / 2:  # material at c0: bad guess
            c0 = None
    if c0 is None:
        c0 = _largest_empty_circle(uv, lo, hi)
    for _ in range(2):  # refine on the hole-edge ring
        c0, r_fit = _circle_fit(_ring_nodes(uv, c0))
    R = params["d_mm"] / 2 if params is not None else r_fit
    return PlateFrame(iu, iv, float(c0[0]), float(c0[1]), float(R),
                      float(lo[0] - c0[0]), float(hi[0] - c0[0]), float(lo[1] - c0[1]), float(hi[1] - c0[1]))


def to_reference(points: np.ndarray, f: PlateFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (sigma, theta) for every point; sigma clamped to [0, 1], always finite."""
    du, dv = points[:, f.iu] - f.cu, points[:, f.iv] - f.cv
    r, th = np.hypot(du, dv), np.arctan2(dv, du)
    c, s = np.cos(th), np.sin(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        tu = np.where(c > 1e-12, f.u_hi / c, np.where(c < -1e-12, f.u_lo / c, np.inf))
        tv = np.where(s > 1e-12, f.v_hi / s, np.where(s < -1e-12, f.v_lo / s, np.inf))
    r_out = np.minimum(tu, tv)
    sv = np.clip((r - f.R) / np.maximum(r_out - f.R, 1e-9), 0.0, 1.0)
    return np.sqrt(sv), th


def hole_ring_count(points: np.ndarray, f: PlateFrame, tol: float = 1e-3) -> int:
    """Number of mesh nodes on the hole edge (|r - R| < tol R): a mesh-refinement descriptor."""
    uv = points[:, [f.iu, f.iv]]
    r = np.hypot(uv[:, 0] - f.cu, uv[:, 1] - f.cv)
    ring = uv[np.abs(r - f.R) < tol * f.R]
    return int(len(np.unique(np.round(ring / (1e-6 * f.R)), axis=0)))  # unique positions (STL-safe)


def detect_params(points: np.ndarray) -> dict[str, float]:
    """Estimate d, W, L and hole offsets (mm) from geometry alone."""
    f = fit_frame(points, None)
    W, L = f.u_hi - f.u_lo, f.v_hi - f.v_lo
    return {"d_mm": 2 * f.R, "W_mm": W, "L_mm": L,
            "offset_w_mm": -(f.u_lo + f.u_hi) / 2, "offset_z_mm": -(f.v_lo + f.v_hi) / 2}


def rasterize(sigma: np.ndarray, theta: np.ndarray, tris: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Linearly interpolate nodal values onto the (NS, NT) reference grid via triangles."""
    X = sigma * (NS - 1)
    Y = (theta + np.pi) / (2 * np.pi) * NT
    tx, ty, tv = X[tris], Y[tris].copy(), values[tris]
    wrap = (ty.max(1) - ty.min(1)) > NT / 2
    ty[wrap] = np.where(ty[wrap] < NT / 2, ty[wrap] + NT, ty[wrap])
    det = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (ty[:, 1] - ty[:, 0])
    ok = np.abs(det) > 1e-14
    tx, ty, tv, det = tx[ok], ty[ok], tv[ok], det[ok]
    i0, j0 = np.ceil(tx.min(1)).astype(int), np.ceil(ty.min(1)).astype(int)
    si, sj = np.floor(tx.max(1)).astype(int) - i0 + 1, np.floor(ty.max(1)).astype(int) - j0 + 1
    G = np.full((NS, NT), np.nan)
    for di in range(int(si.max(initial=0))):
        for dj in range(int(sj.max(initial=0))):
            m = (di < si) & (dj < sj)
            if not m.any():
                continue
            gi, gj = i0[m] + di, j0[m] + dj
            ax, ay = tx[m], ty[m]
            l1 = ((gi - ax[:, 0]) * (ay[:, 2] - ay[:, 0]) - (ax[:, 2] - ax[:, 0]) * (gj - ay[:, 0])) / det[m]
            l2 = ((ax[:, 1] - ax[:, 0]) * (gj - ay[:, 0]) - (gi - ax[:, 0]) * (ay[:, 1] - ay[:, 0])) / det[m]
            l0 = 1 - l1 - l2
            inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9) & (gi >= 0) & (gi < NS)
            val = l0 * tv[m][:, 0] + l1 * tv[m][:, 1] + l2 * tv[m][:, 2]
            G[gi[inside], gj[inside] % NT] = val[inside]
    return _fill_nan(G)


def _fill_nan(G: np.ndarray) -> np.ndarray:
    for _ in range(2):
        for flip in (False, True):
            A = G[::-1] if flip else G
            idx = np.where(~np.isnan(A), np.arange(NS)[:, None], 0)
            np.maximum.accumulate(idx, axis=0, out=idx)
            filled = A[idx, np.arange(NT)]
            A[np.isnan(A)] = filled[np.isnan(A)]
    if np.isnan(G).any():
        G[np.isnan(G)] = np.nanmean(G)
    return G


def grid_lookup(G: np.ndarray, sigma: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of grid(s) G (..., NS, NT) at (sigma, theta); theta periodic."""
    x = np.clip(sigma, 0, 1) * (NS - 1)
    i0 = np.clip(np.floor(x).astype(int), 0, NS - 2)
    fx = x - i0
    y = (theta + np.pi) / (2 * np.pi) * NT
    jf = np.floor(y)
    fy = y - jf
    j0 = jf.astype(int) % NT
    j1 = (j0 + 1) % NT
    return (G[..., i0, j0] * (1 - fx) * (1 - fy) + G[..., i0 + 1, j0] * fx * (1 - fy)
            + G[..., i0, j1] * (1 - fx) * fy + G[..., i0 + 1, j1] * fx * fy)

"""Physics-anchored POD-GP surrogate for the plate-with-hole max principal stress field.

Field:  q = S1 / sigma_nom (dimensionless) on the (sigma, theta) reference grid -> POD -> one GP
        per POD coefficient over dimensionless geometry features.
Peak:   K = peak / sigma_nom learnt as a residual on Heywood: K = K_heywood * (1 + GP(x)).
Inputs mm / N, outputs MPa. Inference (load + predict) needs numpy only.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.geometry import NS, NT, fit_frame, grid_lookup, hole_ring_count, rasterize, to_reference
from src.gp import GP, fit_gp
from src.physics import complete_params, features, heywood_ktn, sigma_nom

if TYPE_CHECKING:
    from src.dataset import Case


@dataclass
class SurrogateConfig:
    """Model settings (all dimensionless)."""
    feature_keys: tuple[str, ...] = ("d/W",)
    energy: float = 0.999999      # POD energy kept
    gp_restarts: int = 4
    gp_iters: int = 300
    seed: int = 0
    peak_source: str = "gp"       # "gp" (Heywood-residual GP) or "field" (max of predicted field)
    peak_match: bool = False      # rescale the field so its max equals the predicted peak
    mesh_feature: bool = True     # add log(#hole-edge nodes) to the K head (FEA discretisation bias)


@dataclass
class Prediction:
    """Nodal S1 mean/std (MPa), peak S1 mean/std (MPa), net-section Ktn mean/std (-)."""
    s1: np.ndarray
    s1_std: np.ndarray
    peak: float
    peak_std: float
    ktn: float
    ktn_std: float


def mesh_descriptor(points: np.ndarray, params: dict) -> float:
    """log(number of hole-edge nodes); NaN if the ring cannot be found (< 16 nodes)."""
    n = hole_ring_count(points, fit_frame(points, complete_params(params)))
    return float(np.log(n)) if n >= 16 else float("nan")


def snapshot(case: "Case") -> np.ndarray:
    """Reference-grid snapshot of q = S1 / sigma_nom for one case, flattened (NS*NT,)."""
    p = complete_params(case.params)
    f = fit_frame(case.points, p)
    sig, th = to_reference(case.points, f)
    return rasterize(sig, th, case.tris, case.s1 / sigma_nom(p)).ravel()


class PlateSurrogate:
    """fit(cases) -> predict(points, params)."""

    def __init__(self, cfg: SurrogateConfig | None = None) -> None:
        self.cfg = cfg or SurrogateConfig()
        self.calib_field = 1.0
        self.calib_peak = 1.0

    # ---------- training ----------
    def fit(self, cases: list["Case"], snapshots: np.ndarray | None = None,
            init: list[np.ndarray] | None = None) -> "PlateSurrogate":
        """Fit POD basis + GPs. ``init`` warm-starts GP hyper-parameters (one run each)."""
        c = self.cfg
        P = [complete_params(k.params) for k in cases]
        X = np.stack([features(p, c.feature_keys) for p in P])
        self.lo, self.hi = X.min(0), X.max(0)
        self.X_raw = X
        Xs = self._scale(X)
        Q = np.stack([snapshot(k) for k in cases]) if snapshots is None else np.asarray(snapshots)
        self.mean = Q.mean(0)
        _, S, Vt = np.linalg.svd(Q - self.mean, full_matrices=False)
        e = np.cumsum(S ** 2) / max((S ** 2).sum(), 1e-300)
        r = max(1, min(int(np.searchsorted(e, c.energy) + 1), int((S > 1e-10 * S[0]).sum())))
        self.basis = Vt[:r]
        A = (Q - self.mean) @ self.basis.T
        self.energy_curve = e
        self.gps = [self._fit1(Xs, A[:, k], init, k) for k in range(r)]
        K = np.array([k.peak / sigma_nom(p) for k, p in zip(cases, P)])
        hw = np.array([heywood_ktn(p["d_mm"] / p["W_mm"]) for p in P])
        self.gp_k = self._fit1(self._kx(Xs, np.array([mesh_descriptor(k.points, k.params) for k in cases]),
                                        fit=True), K / hw - 1.0, init, -1)
        return self

    def _kx(self, Xs: np.ndarray, mdesc: np.ndarray, fit: bool = False) -> np.ndarray:
        """Inputs of the K head: scaled geometry features (+ scaled mesh descriptor)."""
        if not self.cfg.mesh_feature:
            return Xs
        if fit:
            self.m_lo, self.m_hi = float(np.nanmin(mdesc)), float(np.nanmax(mdesc))
            self.m_mean = float(np.nanmean(mdesc))
        md = np.where(np.isfinite(mdesc), mdesc, self.m_mean)
        return np.column_stack([Xs, (md - self.m_lo) / max(self.m_hi - self.m_lo, 1e-9)])

    def _fit1(self, Xs: np.ndarray, y: np.ndarray, init: list | None, k: int) -> GP:
        c = self.cfg
        th = None if init is None or not (-len(init) <= k < len(init) - 1 or k == -1) else init[k]
        return fit_gp(Xs, y, restarts=1 if th is not None else c.gp_restarts,
                      iters=c.gp_iters, seed=c.seed, init=th)

    def gp_thetas(self) -> list[np.ndarray]:
        """Log hyper-parameters of every GP (modes..., K-head last) for warm starts."""
        return [g.theta() for g in self.gps] + [self.gp_k.theta()]

    def _scale(self, X: np.ndarray) -> np.ndarray:
        span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        return (X - self.lo) / span

    # ---------- inference ----------
    def predict_grid(self, params: dict, mdesc: float = float("nan")) -> tuple[np.ndarray, np.ndarray, float, float]:
        """q mean/std grids (NS, NT) and K = peak/sigma_nom mean/std (mdesc: mesh descriptor)."""
        p = complete_params(params)
        x = self._scale(features(p, self.cfg.feature_keys)[None, :])
        mc = np.array([g.predict(x)[0][0] for g in self.gps])
        sc = np.array([g.predict(x)[1][0] for g in self.gps])
        q = self.mean + mc @ self.basis
        qs = np.sqrt((sc ** 2) @ (self.basis ** 2))
        km, ks = self.gp_k.predict(self._kx(x, np.array([mdesc])))
        hw = float(heywood_ktn(p["d_mm"] / p["W_mm"]))
        return q.reshape(NS, NT), qs.reshape(NS, NT), hw * (1 + float(km[0])), hw * float(ks[0])

    def predict(self, points: np.ndarray, params: dict) -> Prediction:
        """Predict nodal S1 (MPa) at ``points`` (N,3 mm) in the given point order."""
        p = complete_params(params)
        f = fit_frame(points, p)
        sig, th = to_reference(points, f)
        n_ring = hole_ring_count(points, f)
        q, qs, K, Ks = self.predict_grid(p, float(np.log(n_ring)) if n_ring >= 16 else float("nan"))
        sn = sigma_nom(p)
        s1 = grid_lookup(q, sig, th) * sn
        std = grid_lookup(qs, sig, th) * sn * self.calib_field
        if self.cfg.peak_source == "field":
            i = int(np.argmax(s1))
            peak, peak_std = float(s1[i]), float(std[i])
        else:
            peak, peak_std = K * sn, Ks * sn * self.calib_peak
        if self.cfg.peak_match and s1.max() > 0:
            s1 = s1 * (peak / s1.max())
        s1 = np.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0)
        std = np.nan_to_num(std, nan=0.0, posinf=0.0, neginf=0.0)
        return Prediction(s1, std, float(peak), float(peak_std), float(peak / sn), float(peak_std / sn))

    # ---------- persistence ----------
    def save(self, path: str | Path) -> None:
        """Save to a compressed .npz (numpy arrays + JSON metadata)."""
        gps, k = self.gps, self.gp_k
        meta = {"cfg": asdict(self.cfg), "calib_field": self.calib_field, "calib_peak": self.calib_peak,
                "lo": self.lo.tolist(), "hi": self.hi.tolist(), "n_modes": len(self.gps),
                "m_lo": getattr(self, "m_lo", 0.0), "m_hi": getattr(self, "m_hi", 1.0),
                "m_mean": getattr(self, "m_mean", 0.0)}
        np.savez_compressed(path, meta=json.dumps(meta), mean=self.mean.astype(np.float32),
                            basis=self.basis.astype(np.float32), X=gps[0].X, Xk=self.gp_k.X, X_raw=self.X_raw,
                            energy=self.energy_curve,
                            ell=np.stack([g.ell for g in gps]), sf2=np.array([g.sf2 for g in gps]),
                            sn2=np.array([g.sn2 for g in gps]), alpha=np.stack([g.alpha for g in gps]),
                            Kinv=np.stack([g.Kinv for g in gps]), ym=np.array([g.ym for g in gps]),
                            ys=np.array([g.ys for g in gps]), k_ell=k.ell,
                            k_hyp=np.array([k.sf2, k.sn2, k.ym, k.ys]), k_alpha=k.alpha, k_Kinv=k.Kinv)

    @classmethod
    def load(cls, path: str | Path) -> "PlateSurrogate":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        cfg = meta["cfg"]
        cfg["feature_keys"] = tuple(cfg["feature_keys"])
        m = cls(SurrogateConfig(**cfg))
        m.calib_field, m.calib_peak = meta["calib_field"], meta["calib_peak"]
        m.lo, m.hi = np.array(meta["lo"]), np.array(meta["hi"])
        m.m_lo, m.m_hi, m.m_mean = meta["m_lo"], meta["m_hi"], meta["m_mean"]
        m.mean, m.basis = z["mean"].astype(np.float64), z["basis"].astype(np.float64)
        m.X_raw, m.energy_curve = z["X_raw"], z["energy"]
        gps = [GP(X=z["X"], ell=z["ell"][i], sf2=float(z["sf2"][i]), sn2=float(z["sn2"][i]),
                  alpha=z["alpha"][i], Kinv=z["Kinv"][i], ym=float(z["ym"][i]), ys=float(z["ys"][i]))
               for i in range(len(z["sf2"]))]
        h = z["k_hyp"]
        m.gps = gps
        m.gp_k = GP(X=z["Xk"], ell=z["k_ell"], sf2=float(h[0]), sn2=float(h[1]), alpha=z["k_alpha"],
                    Kinv=z["k_Kinv"], ym=float(h[2]), ys=float(h[3]))
        return m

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

from src.geometry import NS, NT, SIGMA, THETA, fit_frame, grid_lookup, hole_ring_count, rasterize, to_reference
from src.gp import GP, fit_gp
from src.physics import complete_params, features, heywood_ktn, kirsch_s1, sigma_nom

if TYPE_CHECKING:
    from src.dataset import Case


@dataclass
class SurrogateConfig:
    """Model settings (all dimensionless)."""
    feature_keys: tuple[str, ...] = ("d/W",)
    k_feature_keys: tuple[str, ...] | None = None   # K-head inputs (None: same as feature_keys)
    energy: float = 0.999999      # POD energy kept
    gp_restarts: int = 4
    gp_iters: int = 300
    seed: int = 0
    peak_source: str = "gp"       # "gp" (Heywood-residual GP) or "field" (max of predicted field)
    peak_match: bool = False      # rescale the field so its max equals the predicted peak
    mesh_feature: bool = True     # add log(#hole-edge nodes) to the K head (FEA discretisation bias)
    prior: bool = False           # learn q minus a Kirsch/Heywood analytic prior field
    std_floor: float = 1e-3       # min. std before calibration (fraction of sigma_nom / of peak)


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


def prior_grid(params: dict) -> np.ndarray:
    """Analytic q prior on the reference grid: Kirsch field scaled to the Heywood peak (NS*NT,)."""
    p = complete_params(params)
    R = p["d_mm"] / 2
    u_lo, u_hi = -p["W_mm"] / 2 - p["offset_w_mm"], p["W_mm"] / 2 - p["offset_w_mm"]
    v_lo, v_hi = -p["L_mm"] / 2 - p["offset_z_mm"], p["L_mm"] / 2 - p["offset_z_mm"]
    s, th = np.meshgrid(SIGMA ** 2, THETA, indexing="ij")
    c, sn = np.cos(th), np.sin(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        tu = np.where(c > 1e-12, u_hi / c, np.where(c < -1e-12, u_lo / c, np.inf))
        tv = np.where(sn > 1e-12, v_hi / sn, np.where(sn < -1e-12, v_lo / sn, np.inf))
    r = R + s * (np.minimum(tu, tv) - R)
    k = float(heywood_ktn(p["d_mm"] / p["W_mm"]))
    return kirsch_s1(r, np.arctan2(c, sn), R, k / 3.0).ravel()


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
        self.provenance: dict = {}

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
        if c.prior:
            Q = Q - np.stack([prior_grid(p) for p in P])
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
        Xk = np.stack([features(p, self._kkeys()) for p in P])
        self.k_lo, self.k_hi = Xk.min(0), Xk.max(0)
        self.gp_k = self._fit1(self._kx(self._scale(Xk, self.k_lo, self.k_hi),
                                        np.array([mesh_descriptor(k.points, k.params) for k in cases]),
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

    def _kkeys(self) -> tuple[str, ...]:
        return tuple(self.cfg.k_feature_keys or self.cfg.feature_keys)

    def _scale(self, X: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> np.ndarray:
        lo = self.lo if lo is None else lo
        hi = self.hi if hi is None else hi
        return (X - lo) / np.where(hi > lo, hi - lo, 1.0)

    # ---------- inference ----------
    def predict_grid(self, params: dict, mdesc: float = float("nan")) -> tuple[np.ndarray, np.ndarray, float, float]:
        """q mean/std grids (NS, NT) and K = peak/sigma_nom mean/std (mdesc: mesh descriptor)."""
        p = complete_params(params)
        x = self._scale(features(p, self.cfg.feature_keys)[None, :])
        mc = np.array([g.predict(x)[0][0] for g in self.gps])
        sc = np.array([g.predict(x)[1][0] for g in self.gps])
        q = self.mean + mc @ self.basis + (prior_grid(p) if self.cfg.prior else 0.0)
        qs = np.sqrt((sc ** 2) @ (self.basis ** 2))
        xk = self._scale(features(p, self._kkeys())[None, :], self.k_lo, self.k_hi)
        km, ks = self.gp_k.predict(self._kx(xk, np.array([mdesc])))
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
        std = np.maximum(grid_lookup(qs, sig, th), self.cfg.std_floor) * sn * self.calib_field
        if self.cfg.peak_source == "field":
            i = int(np.argmax(s1))
            peak, peak_std = float(s1[i]), float(std[i])
        else:
            peak, peak_std = K * sn, max(Ks, self.cfg.std_floor * K) * sn * self.calib_peak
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
                "k_lo": self.k_lo.tolist(), "k_hi": self.k_hi.tolist(),
                "m_lo": getattr(self, "m_lo", 0.0), "m_hi": getattr(self, "m_hi", 1.0),
                "m_mean": getattr(self, "m_mean", 0.0), "provenance": self.provenance}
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
        if cfg.get("k_feature_keys") is not None:
            cfg["k_feature_keys"] = tuple(cfg["k_feature_keys"])
        m = cls(SurrogateConfig(**cfg))
        m.calib_field, m.calib_peak = meta["calib_field"], meta["calib_peak"]
        m.lo, m.hi = np.array(meta["lo"]), np.array(meta["hi"])
        m.k_lo, m.k_hi = np.array(meta.get("k_lo", meta["lo"])), np.array(meta.get("k_hi", meta["hi"]))
        m.m_lo, m.m_hi, m.m_mean = meta["m_lo"], meta["m_hi"], meta["m_mean"]
        m.provenance = meta.get("provenance", {})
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

"""Gaussian-process regression in numpy: ARD squared-exponential kernel + white noise.

Hyper-parameters are fitted by maximising the log marginal likelihood with Adam in log space
(analytic gradients). Inputs are expected pre-scaled to ~[0, 1]; targets are standardised here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_BOUNDS = np.array([[np.log(0.03), np.log(30.0)],   # log length-scale (scaled inputs)
                    [np.log(1e-2), np.log(1e2)],    # log signal variance
                    [np.log(1e-9), np.log(1e-1)]])  # log noise variance (standardised y)


@dataclass
class GP:
    """Fitted GP; predict() returns mean and latent std in target units."""
    X: np.ndarray
    ell: np.ndarray
    sf2: float
    sn2: float
    alpha: np.ndarray
    Kinv: np.ndarray
    ym: float
    ys: float

    def predict(self, Xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Ks = kernel(np.atleast_2d(Xs), self.X, self.ell, self.sf2)
        mean = Ks @ self.alpha
        var = np.maximum(self.sf2 - np.einsum("ij,jk,ik->i", Ks, self.Kinv, Ks), 0.0)
        return mean * self.ys + self.ym, np.sqrt(var) * self.ys

    def theta(self) -> np.ndarray:
        return np.concatenate([np.log(self.ell), [np.log(self.sf2), np.log(self.sn2)]])


def kernel(A: np.ndarray, B: np.ndarray, ell: np.ndarray, sf2: float) -> np.ndarray:
    d = (A[:, None, :] - B[None, :, :]) / ell
    return sf2 * np.exp(-0.5 * np.einsum("ijk,ijk->ij", d, d))


def _nll_grad(th: np.ndarray, D2: np.ndarray, z: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    d = D2.shape[2]
    ell2, sf2, sn2 = np.exp(2 * th[:d]), np.exp(th[d]), np.exp(th[d + 1])
    E = np.exp(-0.5 * (D2 / ell2).sum(2))
    K = sf2 * E + (sn2 + 1e-10) * np.eye(len(z))
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return np.inf, np.zeros_like(th), K
    Li = np.linalg.inv(L)
    Kinv = Li.T @ Li
    a = Kinv @ z
    nll = 0.5 * z @ a + np.log(np.diag(L)).sum() + 0.5 * len(z) * np.log(2 * np.pi)
    W = Kinv - np.outer(a, a)
    SE = sf2 * E
    g = np.empty_like(th)
    g[:d] = 0.5 * np.einsum("ij,ijk->k", W * SE, D2 / ell2)
    g[d] = 0.5 * (W * SE).sum()
    g[d + 1] = 0.5 * np.trace(W) * sn2
    return float(nll), g, Kinv


def fit_gp(X: np.ndarray, y: np.ndarray, restarts: int = 4, iters: int = 300, seed: int = 0,
           init: np.ndarray | None = None, lr: float = 0.05) -> GP:
    """Fit a GP to (X, y). ``init`` (log hyper-parameters) warm-starts a single run."""
    X = np.atleast_2d(np.asarray(X, np.float64))
    y = np.asarray(y, np.float64)
    n, d = X.shape
    ym, ys = float(y.mean()), float(y.std()) or 1.0
    z = (y - ym) / ys
    D2 = (X[:, None, :] - X[None, :, :]) ** 2
    lo = np.r_[np.full(d, _BOUNDS[0, 0]), _BOUNDS[1:, 0]]
    hi = np.r_[np.full(d, _BOUNDS[0, 1]), _BOUNDS[1:, 1]]
    rng = np.random.default_rng(seed)
    starts = [init] if init is not None else [
        np.r_[rng.uniform(np.log(0.1), np.log(2.0), d), 0.0, np.log(1e-4)] for _ in range(restarts)]
    best_th, best_nll = None, np.inf
    for th in starts:
        th = np.clip(np.array(th, np.float64), lo, hi)
        m, v = np.zeros_like(th), np.zeros_like(th)
        for t in range(1, iters + 1):
            nll, g, _ = _nll_grad(th, D2, z)
            if nll < best_nll:
                best_nll, best_th = nll, th.copy()
            if not np.isfinite(nll):
                break
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            th = np.clip(th - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8), lo, hi)
    if best_th is None:
        raise RuntimeError("GP fit failed: kernel matrix never positive definite")
    _, _, Kinv = _nll_grad(best_th, D2, z)
    return GP(X=X, ell=np.exp(best_th[:d]), sf2=float(np.exp(best_th[d])), sn2=float(np.exp(best_th[d + 1])),
              alpha=Kinv @ z, Kinv=Kinv, ym=ym, ys=ys)

"""Closed-form plate-with-hole relations used to non-dimensionalise the problem.

Inputs in mm and N; stresses in MPa (N/mm^2). Valid for linear-elastic membrane response.
"""
from __future__ import annotations

import numpy as np

DEFAULT_PARAMS = {"d_mm": 100.0, "t_mm": 5.0, "L_mm": 600.0, "W_mm": 300.0,
                  "offset_w_mm": 0.0, "offset_z_mm": 0.0, "F_N": 100000.0}

FEATURES = {  # dimensionless geometry groups (similarity variables)
    "d/W": lambda p: p["d_mm"] / p["W_mm"],
    "L/W": lambda p: p["L_mm"] / p["W_mm"],
    "ow/W": lambda p: p["offset_w_mm"] / p["W_mm"],
    "oz/L": lambda p: p["offset_z_mm"] / p["L_mm"],
    "t/W": lambda p: p["t_mm"] / p["W_mm"],
    "logL/W": lambda p: float(np.log(p["L_mm"] / p["W_mm"])),
    # eccentric hole: radius over distance from hole centre to the nearer long edge
    "R/e": lambda p: (p["d_mm"] / 2) / (p["W_mm"] / 2 - abs(p["offset_w_mm"])),
}


def complete_params(params: dict) -> dict[str, float]:
    """Fill missing inputs from DEFAULT_PARAMS and cast everything to float; extra keys dropped."""
    return {k: float(params.get(k, v)) for k, v in DEFAULT_PARAMS.items()}


def sigma_nom(p: dict[str, float]) -> float:
    """Net-section nominal stress F / ((W - d) t) in MPa."""
    return p["F_N"] / ((p["W_mm"] - p["d_mm"]) * p["t_mm"])


def heywood_ktn(d_over_w: float | np.ndarray) -> float | np.ndarray:
    """Heywood net-section stress concentration factor 2 + (1 - d/W)^3 (dimensionless)."""
    return 2.0 + (1.0 - np.asarray(d_over_w)) ** 3


def features(p: dict[str, float], keys: tuple[str, ...]) -> np.ndarray:
    """Dimensionless feature vector for the given feature keys."""
    return np.array([FEATURES[k](p) for k in keys], np.float64)


def kirsch_s1(r: np.ndarray, phi: np.ndarray, a: float, s_inf: float) -> np.ndarray:
    """Max principal stress (MPa) around a hole of radius a (mm) in an infinite plate.

    ``phi`` is measured from the load axis; ``s_inf`` is the remote uniaxial stress (MPa).
    """
    q2, q4 = (a / r) ** 2, (a / r) ** 4
    c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
    srr = 0.5 * s_inf * (1 - q2) + 0.5 * s_inf * (1 - 4 * q2 + 3 * q4) * c2
    stt = 0.5 * s_inf * (1 + q2) - 0.5 * s_inf * (1 + 3 * q4) * c2
    trt = -0.5 * s_inf * (1 + 2 * q2 - 3 * q4) * s2
    return 0.5 * (srr + stt) + np.sqrt((0.5 * (srr - stt)) ** 2 + trt ** 2)

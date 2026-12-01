"""Calibrated trust grade for ensemble peak-stress predictions.

The ensemble spread alone misses a bias that all members share (e.g. the 217 mm-hole geometry: spread
under 1 %, peak 8 % high). So the 95 % band on the peak error gets a floor fitted on VALIDATION residuals:

    band = sqrt(floor^2 + (z * spread)^2)            [percent of the predicted peak]

floor is the smallest value for which at least `coverage` of the validation cases have |peak error| <= band
(split-conformal quantile with the finite-sample correction ceil((n + 1) * coverage) / n). The grade then
says how wide that band is, so it can never claim more confidence than validation supports.
Blind-test cases must never be used to fit the floor: `check_roles` enforces that.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TrustConfig:
    z: float = 1.96          # members' std -> 95 % band
    coverage: float = 0.90   # share of validation cases the band must contain
    high_pct: float = 5.0    # band <= high_pct -> HIGH
    medium_pct: float = 10.0  # band <= medium_pct -> MEDIUM, else LOW


DEFAULT = TrustConfig()


def ensemble_stamp(model_path: str) -> str:
    """Run ID without the seed suffix, e.g. '20261201-025624_9ddb83b' for .../<stamp>_seed0/model.pt."""
    parts = re.split(r"[\\/]", model_path)
    run = parts[-2] if len(parts) > 1 else parts[-1]
    return re.sub(r"_seed\d+$", "", run)


def peak_band_pct(spread_pct: float, floor_pct: float, z: float = TrustConfig.z) -> float:
    """95 % band on the peak error, percent of the predicted peak."""
    return math.hypot(floor_pct, z * spread_pct)


def fit_floor(errors_pct: list[float], spreads_pct: list[float], cfg: TrustConfig = DEFAULT) -> float:
    """Smallest floor (percent) so that >= cfg.coverage of the cases satisfy |error| <= band."""
    n = len(errors_pct)
    if n == 0 or n != len(spreads_pct):
        raise ValueError("need one spread per error and at least one case")
    resid = sorted(math.sqrt(max(0.0, e * e - (cfg.z * s) ** 2)) for e, s in zip(errors_pct, spreads_pct))
    k = math.ceil((n + 1) * cfg.coverage)
    if k > n:
        raise ValueError(f"{n} validation cases are too few for {cfg.coverage:.0%} coverage; lower the coverage")
    return resid[k - 1]


def grade(band_pct: float, warnings: list[str], cfg: TrustConfig = DEFAULT) -> str:
    """HIGH / MEDIUM / LOW from the band width; any input-range or leak warning gives LOW."""
    if warnings or not math.isfinite(band_pct) or band_pct > cfg.medium_pct:
        return "LOW"
    return "MEDIUM" if band_pct > cfg.high_pct else "HIGH"


def check_roles(case_names: list[str], cases: dict, role: str = "val") -> None:
    """Raise unless every case has `role` in data/splits.json ('cases' dict: pack -> name -> {role, ...})."""
    roles = {n: v["role"] for d in cases.values() for n, v in d.items()}
    bad = sorted(n for n in case_names if roles.get(n) != role)
    if bad:
        raise ValueError(f"not {role} cases (calibrating on them would leak): {', '.join(bad)}")


def calibration_record(floor_pct: float, stamp: str, n_cases: int, n_meshes: int, coverage_seen: float,
                       source: str, cfg: TrustConfig = DEFAULT) -> dict:
    """What predict.py reads back (results/calibration/<stamp>/trust_calibration.json)."""
    return {"ensemble": stamp, "floor_pct": floor_pct, **asdict(cfg), "n_val_cases": n_cases,
            "n_val_meshes": n_meshes, "val_coverage": coverage_seen, "source": source}

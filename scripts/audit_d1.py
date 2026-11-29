"""Methodology audit on D1: negative control, extrapolation and mesh-series hold-out tests.

Usage: python -m scripts.audit_d1   -> prints a table and writes results/d1/audit.json
"""
from __future__ import annotations

import json
import time

import numpy as np

from src.dataset import load_pack
from src.metrics import aggregate, case_metrics
from src.model import PlateSurrogate, SurrogateConfig, mesh_descriptor, snapshot
from src.physics import sigma_nom

SEED = 0


def evaluate(cases, snaps, train, test, cfg, permute=None) -> dict:
    """Fit on ``train`` indices, score on ``test``; ``permute`` reassigns targets to wrong inputs."""
    tr_cases = [cases[i] for i in train]
    tr_snaps = snaps[train]
    if permute is not None:  # negative control: fields/peaks attached to the wrong geometry
        tr_snaps = tr_snaps[permute]
        peaks = [tr_cases[j].peak * sigma_nom(tr_cases[k].params) / sigma_nom(tr_cases[j].params)
                 for k, j in enumerate(permute)]
        tr_cases = [type(c)(**{**c.__dict__, "peak": p}) for c, p in zip(tr_cases, peaks)]
    m = PlateSurrogate(cfg).fit(tr_cases, tr_snaps)
    rows = []
    for i in test:
        c = cases[i]
        pr = m.predict(c.points, c.params)
        rows.append(case_metrics(pr.s1, c.s1, pr.peak, c.peak, pr.ktn, c.ktn))
    return aggregate(rows)


def main() -> None:
    t0 = time.time()
    cases = load_pack("", cache="data/d1/cache.npz")
    snaps = np.stack([snapshot(c) for c in cases])
    n = len(cases)
    dW = np.array([c.params["d_mm"] / c.params["W_mm"] for c in cases])
    ring = np.exp([mesh_descriptor(c.points, c.params) for c in cases])
    fine = ring > 800  # the two interleaved mesh series (Train11x is finer at the hole)
    cfg = SurrogateConfig(gp_restarts=2, gp_iters=200, seed=SEED)
    cfg_nomesh = SurrogateConfig(gp_restarts=2, gp_iters=200, seed=SEED, mesh_feature=False)
    rng = np.random.default_rng(SEED)
    out = {}

    # A. negative control: LOO with targets shuffled among training cases
    rows = []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        rows.append(evaluate(cases, snaps, tr, [i], cfg, permute=rng.permutation(n - 1)))
    out["A_negative_control_shuffled_LOO"] = {k: float(np.mean([r[k] for r in rows])) for k in ("overall", "global", "field")}
    # B. extrapolation blocks
    lo, hi = np.flatnonzero(dW <= 0.45), np.flatnonzero(dW > 0.45)
    out["B1_train_dW<=0.45_test_dW>0.45"] = evaluate(cases, snaps, lo, hi, cfg)
    out["B2_train_dW>0.45_test_dW<=0.45"] = evaluate(cases, snaps, hi, lo, cfg)
    inner = np.flatnonzero((dW > 0.15) & (dW < 0.75))
    edges = np.flatnonzero((dW <= 0.15) | (dW >= 0.75))
    out["B3_train_interior_test_edges"] = evaluate(cases, snaps, inner, edges, cfg)
    # C. mesh-series hold-out (is the mesh feature overfitting?)
    for name, c in (("with_mesh_feature", cfg), ("without_mesh_feature", cfg_nomesh)):
        out[f"C1_train_coarse_test_fine_{name}"] = evaluate(cases, snaps, np.flatnonzero(~fine), np.flatnonzero(fine), c)
        out[f"C2_train_fine_test_coarse_{name}"] = evaluate(cases, snaps, np.flatnonzero(fine), np.flatnonzero(~fine), c)
    out["runtime_s"] = time.time() - t0
    (__import__("pathlib").Path("results/d1/audit.json")).write_text(json.dumps(out, indent=2))
    print(f"{'test':52s} overall global  field")
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k:52s} {v['overall']:.4f} {v['global']:.4f} {v['field']:.4f}")
    print(f"runtime {out['runtime_s']:.0f}s; coarse ring nodes {sorted(ring[~fine].astype(int))}, fine {sorted(ring[fine].astype(int))}")


if __name__ == "__main__":
    main()
